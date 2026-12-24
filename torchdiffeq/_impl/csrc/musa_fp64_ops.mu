#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/ScalarType.h>
#include <musa_runtime.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>

namespace {

// ---------------------------------------------------------------------------
// Native MUSA FP64 GPU kernels
// ---------------------------------------------------------------------------

enum UnaryOpKind : int {
    OP_SQRT = 0,
    OP_RSQRT = 1,
    OP_EXP = 2,
    OP_LOG = 3,
    OP_TANH = 4,
};

__global__ void fp64_unary_kernel(const double* __restrict__ in,
                                  double* __restrict__ out,
                                  int64_t n,
                                  int kind) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double x = in[idx];
    double y = x;
    switch (kind) {
        case OP_SQRT:  y = sqrt(x); break;
        case OP_RSQRT: y = 1.0 / sqrt(x); break;
        case OP_EXP:   y = exp(x); break;
        case OP_LOG:   y = log(x); break;
        case OP_TANH:  y = tanh(x); break;
    }
    out[idx] = y;
}

__global__ void fp64_tanh_backward_kernel(const double* __restrict__ grad_out,
                                          const double* __restrict__ output,
                                          double* __restrict__ grad_in,
                                          int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double y = output[idx];
    grad_in[idx] = grad_out[idx] * (1.0 - y * y);
}

__global__ void fp64_clamp_kernel(const double* __restrict__ in,
                                  double* __restrict__ out,
                                  int64_t n,
                                  bool has_min,
                                  double min_val,
                                  bool has_max,
                                  double max_val) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double x = in[idx];
    if (has_min && x < min_val) x = min_val;
    if (has_max && x > max_val) x = max_val;
    out[idx] = x;
}

enum BinaryOpKind : int {
    BOP_MAXIMUM = 0,
    BOP_MINIMUM = 1,
    BOP_DIV = 2,
};

__global__ void fp64_binary_kernel(const double* __restrict__ a,
                                   const double* __restrict__ b,
                                   double* __restrict__ out,
                                   int64_t n,
                                   int kind) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double va = a[idx];
    double vb = b[idx];
    double res = 0.0;
    switch (kind) {
        case BOP_MAXIMUM:
            if (isnan(va) || isnan(vb)) res = NAN;
            else res = (va > vb) ? va : vb;
            break;
        case BOP_MINIMUM:
            if (isnan(va) || isnan(vb)) res = NAN;
            else res = (va < vb) ? va : vb;
            break;
        case BOP_DIV:
            res = va / vb;
            break;
    }
    out[idx] = res;
}

__global__ void fp64_where_kernel(const bool* __restrict__ cond,
                                  const double* __restrict__ a,
                                  const double* __restrict__ b,
                                  double* __restrict__ out,
                                  int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = cond[idx] ? a[idx] : b[idx];
}

// ---------------------------------------------------------------------------
// Saved original PrivateUse1 kernels so non-FP64 tensors use torch_musa directly
// ---------------------------------------------------------------------------

static std::unordered_map<std::string, c10::SafeKernelFunction> g_orig_kernels;

static std::string make_key(const char* name, const char* overload) {
    return std::string(name) + "|" + std::string(overload);
}

static void save_orig_kernel(const char* name, const char* overload) {
    auto op = c10::Dispatcher::singleton().findSchemaOrThrow(name, overload);
    auto k = op.getComputedKernelForDispatchKey(c10::DispatchKey::PrivateUse1);
    g_orig_kernels.emplace(make_key(name, overload), std::move(k));
}

template <typename... Args>
static at::Tensor call_orig_tensor(const char* name, const char* overload, Args&&... args) {
    auto it = g_orig_kernels.find(make_key(name, overload));
    TORCH_CHECK(it != g_orig_kernels.end(), "Original PrivateUse1 kernel not captured for ", name, ".", overload);
    torch::jit::Stack stack;
    (stack.emplace_back(std::forward<Args>(args)), ...);
    it->second.callBoxed(it->second.opHandle(), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), &stack);
    return stack.back().toTensor();
}

template <typename... Args>
static at::Tensor& call_orig_tensor_ref(at::Tensor& ret, const char* name, const char* overload, Args&&... args) {
    auto it = g_orig_kernels.find(make_key(name, overload));
    TORCH_CHECK(it != g_orig_kernels.end(), "Original PrivateUse1 kernel not captured for ", name, ".", overload);
    torch::jit::Stack stack;
    (stack.emplace_back(std::forward<Args>(args)), ...);
    it->second.callBoxed(it->second.opHandle(), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), &stack);
    return ret;
}

inline int64_t grid_size(int64_t n, int threads = 256) {
    return (n + threads - 1) / threads;
}

// ---------------------------------------------------------------------------
// Unary FP64 implementations
// ---------------------------------------------------------------------------

static at::Tensor run_fp64_unary(const at::Tensor& self, UnaryOpKind kind) {
    c10::DeviceGuard guard(self.device());
    auto in_c = self.contiguous();
    auto out = at::empty_like(in_c);
    int64_t n = in_c.numel();
    if (n > 0) {
        int threads = 256;
        fp64_unary_kernel<<<grid_size(n, threads), threads>>>(
            in_c.data_ptr<double>(), out.data_ptr<double>(), n, static_cast<int>(kind));
    }
    return out;
}

static at::Tensor& run_fp64_unary_out(const at::Tensor& self, at::Tensor& out, UnaryOpKind kind) {
    c10::DeviceGuard guard(self.device());
    auto res = run_fp64_unary(self, kind);
    out.resize_(self.sizes());
    out.copy_(res);
    return out;
}

#define DEFINE_UNARY_HANDLERS(OPNAME, ENUMVAL)                                                  \
static at::Tensor musa_fp64_##OPNAME(const at::Tensor& self) {                                  \
    if (self.scalar_type() == at::kDouble) {                                                    \
        return run_fp64_unary(self, ENUMVAL);                                                   \
    }                                                                                           \
    return call_orig_tensor("aten::" #OPNAME, "", self);                                        \
}                                                                                               \
static at::Tensor& musa_fp64_##OPNAME##_out(const at::Tensor& self, at::Tensor& out) {          \
    if (self.scalar_type() == at::kDouble || out.scalar_type() == at::kDouble) {                \
        return run_fp64_unary_out(self.to(at::kDouble), out, ENUMVAL);                          \
    }                                                                                           \
    return call_orig_tensor_ref(out, "aten::" #OPNAME, "out", self, out);                       \
}                                                                                               \
static at::Tensor& musa_fp64_##OPNAME##_(at::Tensor& self) {                                    \
    if (self.scalar_type() == at::kDouble) {                                                    \
        auto res = run_fp64_unary(self, ENUMVAL);                                               \
        self.copy_(res);                                                                        \
        return self;                                                                            \
    }                                                                                           \
    return call_orig_tensor_ref(self, "aten::" #OPNAME "_", "", self);                          \
}

DEFINE_UNARY_HANDLERS(sqrt, OP_SQRT)
DEFINE_UNARY_HANDLERS(rsqrt, OP_RSQRT)
DEFINE_UNARY_HANDLERS(exp, OP_EXP)
DEFINE_UNARY_HANDLERS(log, OP_LOG)
DEFINE_UNARY_HANDLERS(tanh, OP_TANH)

// ---------------------------------------------------------------------------
// tanh_backward FP64
// ---------------------------------------------------------------------------

static at::Tensor run_fp64_tanh_bwd(const at::Tensor& grad_output, const at::Tensor& output) {
    c10::DeviceGuard guard(grad_output.device());
    auto b = at::broadcast_tensors({grad_output.to(at::kDouble), output.to(at::kDouble)});
    auto g_c = b[0].contiguous();
    auto o_c = b[1].contiguous();
    auto out = at::empty_like(g_c);
    int64_t n = g_c.numel();
    if (n > 0) {
        int threads = 256;
        fp64_tanh_backward_kernel<<<grid_size(n, threads), threads>>>(
            g_c.data_ptr<double>(), o_c.data_ptr<double>(), out.data_ptr<double>(), n);
    }
    return out;
}

static at::Tensor musa_fp64_tanh_backward(const at::Tensor& grad_output, const at::Tensor& output) {
    if (grad_output.scalar_type() == at::kDouble || output.scalar_type() == at::kDouble) {
        return run_fp64_tanh_bwd(grad_output, output);
    }
    return call_orig_tensor("aten::tanh_backward", "", grad_output, output);
}

static at::Tensor& musa_fp64_tanh_backward_out(const at::Tensor& grad_output,
                                               const at::Tensor& output,
                                               at::Tensor& grad_input) {
    if (grad_output.scalar_type() == at::kDouble || output.scalar_type() == at::kDouble ||
        grad_input.scalar_type() == at::kDouble) {
        auto res = run_fp64_tanh_bwd(grad_output, output);
        grad_input.resize_(res.sizes());
        grad_input.copy_(res);
        return grad_input;
    }
    return call_orig_tensor_ref(grad_input, "aten::tanh_backward", "grad_input", grad_output, output, grad_input);
}

// ---------------------------------------------------------------------------
// clamp / clamp_min / clamp_max FP64
// ---------------------------------------------------------------------------

static at::Tensor run_fp64_clamp(const at::Tensor& self,
                                 const std::optional<at::Scalar>& min_s,
                                 const std::optional<at::Scalar>& max_s) {
    c10::DeviceGuard guard(self.device());
    auto in_c = self.contiguous();
    auto out = at::empty_like(in_c);
    int64_t n = in_c.numel();
    if (n > 0) {
        bool has_min = min_s.has_value();
        bool has_max = max_s.has_value();
        double min_v = has_min ? min_s->toDouble() : 0.0;
        double max_v = has_max ? max_s->toDouble() : 0.0;
        int threads = 256;
        fp64_clamp_kernel<<<grid_size(n, threads), threads>>>(
            in_c.data_ptr<double>(), out.data_ptr<double>(), n, has_min, min_v, has_max, max_v);
    }
    return out;
}

static at::Tensor musa_fp64_clamp(const at::Tensor& self,
                                  const std::optional<at::Scalar>& min_s,
                                  const std::optional<at::Scalar>& max_s) {
    if (self.scalar_type() == at::kDouble) {
        return run_fp64_clamp(self, min_s, max_s);
    }
    return call_orig_tensor("aten::clamp", "", self, min_s, max_s);
}

static at::Tensor& musa_fp64_clamp_out(const at::Tensor& self,
                                       const std::optional<at::Scalar>& min_s,
                                       const std::optional<at::Scalar>& max_s,
                                       at::Tensor& out) {
    if (self.scalar_type() == at::kDouble || out.scalar_type() == at::kDouble) {
        auto res = run_fp64_clamp(self.to(at::kDouble), min_s, max_s);
        out.resize_(self.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::clamp", "out", self, min_s, max_s, out);
}

static at::Tensor& musa_fp64_clamp_(at::Tensor& self,
                                    const std::optional<at::Scalar>& min_s,
                                    const std::optional<at::Scalar>& max_s) {
    if (self.scalar_type() == at::kDouble) {
        auto res = run_fp64_clamp(self, min_s, max_s);
        self.copy_(res);
        return self;
    }
    return call_orig_tensor_ref(self, "aten::clamp_", "", self, min_s, max_s);
}

static at::Tensor musa_fp64_clamp_min(const at::Tensor& self, const at::Scalar& min_s) {
    if (self.scalar_type() == at::kDouble) {
        return run_fp64_clamp(self, std::optional<at::Scalar>(min_s), std::nullopt);
    }
    return call_orig_tensor("aten::clamp_min", "", self, min_s);
}

static at::Tensor& musa_fp64_clamp_min_out(const at::Tensor& self, const at::Scalar& min_s, at::Tensor& out) {
    if (self.scalar_type() == at::kDouble || out.scalar_type() == at::kDouble) {
        auto res = run_fp64_clamp(self.to(at::kDouble), std::optional<at::Scalar>(min_s), std::nullopt);
        out.resize_(self.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::clamp_min", "out", self, min_s, out);
}

static at::Tensor& musa_fp64_clamp_min_(at::Tensor& self, const at::Scalar& min_s) {
    if (self.scalar_type() == at::kDouble) {
        auto res = run_fp64_clamp(self, std::optional<at::Scalar>(min_s), std::nullopt);
        self.copy_(res);
        return self;
    }
    return call_orig_tensor_ref(self, "aten::clamp_min_", "", self, min_s);
}

static at::Tensor musa_fp64_clamp_max(const at::Tensor& self, const at::Scalar& max_s) {
    if (self.scalar_type() == at::kDouble) {
        return run_fp64_clamp(self, std::nullopt, std::optional<at::Scalar>(max_s));
    }
    return call_orig_tensor("aten::clamp_max", "", self, max_s);
}

static at::Tensor& musa_fp64_clamp_max_out(const at::Tensor& self, const at::Scalar& max_s, at::Tensor& out) {
    if (self.scalar_type() == at::kDouble || out.scalar_type() == at::kDouble) {
        auto res = run_fp64_clamp(self.to(at::kDouble), std::nullopt, std::optional<at::Scalar>(max_s));
        out.resize_(self.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::clamp_max", "out", self, max_s, out);
}

static at::Tensor& musa_fp64_clamp_max_(at::Tensor& self, const at::Scalar& max_s) {
    if (self.scalar_type() == at::kDouble) {
        auto res = run_fp64_clamp(self, std::nullopt, std::optional<at::Scalar>(max_s));
        self.copy_(res);
        return self;
    }
    return call_orig_tensor_ref(self, "aten::clamp_max_", "", self, max_s);
}

// ---------------------------------------------------------------------------
// Binary FP64 (maximum, minimum, div.Tensor)
// ---------------------------------------------------------------------------

static at::Tensor run_fp64_binary(const at::Tensor& self, const at::Tensor& other, BinaryOpKind kind) {
    auto dev = self.is_privateuseone() ? self.device() : other.device();
    c10::DeviceGuard guard(dev);
    auto a = self.to(dev, at::kDouble);
    auto b = other.to(dev, at::kDouble);
    auto broadcasted = at::broadcast_tensors({a, b});
    auto a_c = broadcasted[0].contiguous();
    auto b_c = broadcasted[1].contiguous();
    auto out = at::empty_like(a_c);
    int64_t n = a_c.numel();
    if (n > 0) {
        int threads = 256;
        fp64_binary_kernel<<<grid_size(n, threads), threads>>>(
            a_c.data_ptr<double>(), b_c.data_ptr<double>(), out.data_ptr<double>(), n, static_cast<int>(kind));
    }
    return out;
}

static at::Tensor musa_fp64_maximum(const at::Tensor& self, const at::Tensor& other) {
    if (at::result_type(self, other) == at::kDouble) {
        return run_fp64_binary(self, other, BOP_MAXIMUM);
    }
    return call_orig_tensor("aten::maximum", "", self, other);
}

static at::Tensor& musa_fp64_maximum_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
    if (at::result_type(self, other) == at::kDouble || out.scalar_type() == at::kDouble) {
        auto res = run_fp64_binary(self, other, BOP_MAXIMUM);
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::maximum", "out", self, other, out);
}

static at::Tensor musa_fp64_minimum(const at::Tensor& self, const at::Tensor& other) {
    if (at::result_type(self, other) == at::kDouble) {
        return run_fp64_binary(self, other, BOP_MINIMUM);
    }
    return call_orig_tensor("aten::minimum", "", self, other);
}

static at::Tensor& musa_fp64_minimum_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
    if (at::result_type(self, other) == at::kDouble || out.scalar_type() == at::kDouble) {
        auto res = run_fp64_binary(self, other, BOP_MINIMUM);
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::minimum", "out", self, other, out);
}

static at::Tensor run_fp64_clamp_tensor(const at::Tensor& self,
                                        const std::optional<at::Tensor>& min_t,
                                        const std::optional<at::Tensor>& max_t) {
    at::Tensor res = self;
    if (min_t.has_value() && min_t->defined()) {
        res = run_fp64_binary(res, *min_t, BOP_MAXIMUM);
    }
    if (max_t.has_value() && max_t->defined()) {
        res = run_fp64_binary(res, *max_t, BOP_MINIMUM);
    }
    return res;
}

static at::Tensor musa_fp64_clamp_tensor(const at::Tensor& self,
                                         const std::optional<at::Tensor>& min_t,
                                         const std::optional<at::Tensor>& max_t) {
    bool is_fp64 = (self.scalar_type() == at::kDouble) ||
                   (min_t.has_value() && min_t->defined() && min_t->scalar_type() == at::kDouble) ||
                   (max_t.has_value() && max_t->defined() && max_t->scalar_type() == at::kDouble);
    if (is_fp64) {
        return run_fp64_clamp_tensor(self, min_t, max_t);
    }
    return call_orig_tensor("aten::clamp", "Tensor", self, min_t, max_t);
}

static at::Tensor& musa_fp64_clamp_tensor_out(const at::Tensor& self,
                                              const std::optional<at::Tensor>& min_t,
                                              const std::optional<at::Tensor>& max_t,
                                              at::Tensor& out) {
    bool is_fp64 = (self.scalar_type() == at::kDouble) || (out.scalar_type() == at::kDouble) ||
                   (min_t.has_value() && min_t->defined() && min_t->scalar_type() == at::kDouble) ||
                   (max_t.has_value() && max_t->defined() && max_t->scalar_type() == at::kDouble);
    if (is_fp64) {
        auto res = run_fp64_clamp_tensor(self, min_t, max_t);
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::clamp", "Tensor_out", self, min_t, max_t, out);
}

static at::Tensor& musa_fp64_clamp_tensor_(at::Tensor& self,
                                           const std::optional<at::Tensor>& min_t,
                                           const std::optional<at::Tensor>& max_t) {
    bool is_fp64 = (self.scalar_type() == at::kDouble) ||
                   (min_t.has_value() && min_t->defined() && min_t->scalar_type() == at::kDouble) ||
                   (max_t.has_value() && max_t->defined() && max_t->scalar_type() == at::kDouble);
    if (is_fp64) {
        auto res = run_fp64_clamp_tensor(self, min_t, max_t);
        self.copy_(res);
        return self;
    }
    return call_orig_tensor_ref(self, "aten::clamp_", "Tensor", self, min_t, max_t);
}

static at::Tensor musa_fp64_clamp_min_tensor(const at::Tensor& self, const at::Tensor& min_t) {
    if (at::result_type(self, min_t) == at::kDouble) {
        return run_fp64_binary(self, min_t, BOP_MAXIMUM);
    }
    return call_orig_tensor("aten::clamp_min", "Tensor", self, min_t);
}

static at::Tensor& musa_fp64_clamp_min_tensor_out(const at::Tensor& self, const at::Tensor& min_t, at::Tensor& out) {
    if (at::result_type(self, min_t) == at::kDouble || out.scalar_type() == at::kDouble) {
        auto res = run_fp64_binary(self, min_t, BOP_MAXIMUM);
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::clamp_min", "Tensor_out", self, min_t, out);
}

static at::Tensor& musa_fp64_clamp_min_tensor_(at::Tensor& self, const at::Tensor& min_t) {
    if (at::result_type(self, min_t) == at::kDouble) {
        auto res = run_fp64_binary(self, min_t, BOP_MAXIMUM);
        self.copy_(res);
        return self;
    }
    return call_orig_tensor_ref(self, "aten::clamp_min_", "Tensor", self, min_t);
}

static at::Tensor musa_fp64_clamp_max_tensor(const at::Tensor& self, const at::Tensor& max_t) {
    if (at::result_type(self, max_t) == at::kDouble) {
        return run_fp64_binary(self, max_t, BOP_MINIMUM);
    }
    return call_orig_tensor("aten::clamp_max", "Tensor", self, max_t);
}

static at::Tensor& musa_fp64_clamp_max_tensor_out(const at::Tensor& self, const at::Tensor& max_t, at::Tensor& out) {
    if (at::result_type(self, max_t) == at::kDouble || out.scalar_type() == at::kDouble) {
        auto res = run_fp64_binary(self, max_t, BOP_MINIMUM);
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::clamp_max", "Tensor_out", self, max_t, out);
}

static at::Tensor& musa_fp64_clamp_max_tensor_(at::Tensor& self, const at::Tensor& max_t) {
    if (at::result_type(self, max_t) == at::kDouble) {
        auto res = run_fp64_binary(self, max_t, BOP_MINIMUM);
        self.copy_(res);
        return self;
    }
    return call_orig_tensor_ref(self, "aten::clamp_max_", "Tensor", self, max_t);
}

static at::Tensor musa_fp64_div_tensor(const at::Tensor& self, const at::Tensor& other) {
    if (at::result_type(self, other) == at::kDouble) {
        return run_fp64_binary(self, other, BOP_DIV);
    }
    return call_orig_tensor("aten::div", "Tensor", self, other);
}

// ---------------------------------------------------------------------------
// where.self / where.self_out FP64
// ---------------------------------------------------------------------------

static at::Tensor run_fp64_where(const at::Tensor& cond, const at::Tensor& self, const at::Tensor& other) {
    auto dev = self.is_privateuseone() ? self.device()
               : (other.is_privateuseone() ? other.device() : cond.device());
    c10::DeviceGuard guard(dev);
    auto c_b = cond.to(dev, at::kBool);
    auto a_d = self.to(dev, at::kDouble);
    auto b_d = other.to(dev, at::kDouble);
    auto bc = at::broadcast_tensors({c_b, a_d, b_d});
    auto c_c = bc[0].contiguous();
    auto a_c = bc[1].contiguous();
    auto b_c = bc[2].contiguous();
    auto out = at::empty_like(a_c);
    int64_t n = a_c.numel();
    if (n > 0) {
        int threads = 256;
        fp64_where_kernel<<<grid_size(n, threads), threads>>>(
            c_c.data_ptr<bool>(), a_c.data_ptr<double>(), b_c.data_ptr<double>(),
            out.data_ptr<double>(), n);
    }
    return out;
}

static at::Tensor musa_fp64_where(const at::Tensor& cond, const at::Tensor& self, const at::Tensor& other) {
    if (at::result_type(self, other) == at::kDouble) {
        return run_fp64_where(cond, self, other);
    }
    return call_orig_tensor("aten::where", "self", cond, self, other);
}

static at::Tensor& musa_fp64_where_out(const at::Tensor& cond,
                                       const at::Tensor& self,
                                       const at::Tensor& other,
                                       at::Tensor& out) {
    if (at::result_type(self, other) == at::kDouble || out.scalar_type() == at::kDouble) {
        auto res = run_fp64_where(cond, self, other);
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::where", "self_out", cond, self, other, out);
}

// ---------------------------------------------------------------------------
// dot / dot.out FP64 (pure GPU elementwise mul + sum)
// ---------------------------------------------------------------------------

static at::Tensor musa_fp64_dot(const at::Tensor& self, const at::Tensor& other) {
    if (self.scalar_type() == at::kDouble || other.scalar_type() == at::kDouble) {
        return (self * other).sum();
    }
    return call_orig_tensor("aten::dot", "", self, other);
}

static at::Tensor& musa_fp64_dot_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
    if (self.scalar_type() == at::kDouble || other.scalar_type() == at::kDouble ||
        out.scalar_type() == at::kDouble) {
        auto res = (self * other).sum();
        out.resize_({});
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::dot", "out", self, other, out);
}

// ---------------------------------------------------------------------------
// mm / mm.out & bmm / bmm.out FP64 (ensure contiguous inputs for mublasDgemm)
// ---------------------------------------------------------------------------

static at::Tensor musa_fp64_mm(const at::Tensor& self, const at::Tensor& mat2) {
    if (self.scalar_type() == at::kDouble || mat2.scalar_type() == at::kDouble) {
        return call_orig_tensor("aten::mm", "", self.contiguous(), mat2.contiguous());
    }
    return call_orig_tensor("aten::mm", "", self, mat2);
}

static at::Tensor& musa_fp64_mm_out(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
    if (self.scalar_type() == at::kDouble || mat2.scalar_type() == at::kDouble ||
        out.scalar_type() == at::kDouble) {
        if (out.is_contiguous()) {
            return call_orig_tensor_ref(out, "aten::mm", "out", self.contiguous(), mat2.contiguous(), out);
        }
        auto res = call_orig_tensor("aten::mm", "", self.contiguous(), mat2.contiguous());
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::mm", "out", self, mat2, out);
}

static at::Tensor run_fp64_bmm(const at::Tensor& self, const at::Tensor& mat2) {
    auto a = self.contiguous();
    auto b = mat2.contiguous();
    int64_t batch = a.size(0);
    int64_t m = a.size(1);
    int64_t n = b.size(2);
    auto out = at::empty({batch, m, n}, a.options());
    for (int64_t i = 0; i < batch; ++i) {
        auto slice = call_orig_tensor("aten::mm", "", a[i], b[i]);
        out[i].copy_(slice);
    }
    return out;
}

static at::Tensor musa_fp64_bmm(const at::Tensor& self, const at::Tensor& mat2) {
    if (self.scalar_type() == at::kDouble || mat2.scalar_type() == at::kDouble) {
        return run_fp64_bmm(self, mat2);
    }
    return call_orig_tensor("aten::bmm", "", self, mat2);
}

static at::Tensor& musa_fp64_bmm_out(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
    if (self.scalar_type() == at::kDouble || mat2.scalar_type() == at::kDouble ||
        out.scalar_type() == at::kDouble) {
        auto res = run_fp64_bmm(self, mat2);
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::bmm", "out", self, mat2, out);
}

// ---------------------------------------------------------------------------
// addmm / addmm.out & mv / mv.out FP64 (route through contiguous at::mm)
// ---------------------------------------------------------------------------

static at::Tensor run_fp64_addmm(const at::Tensor& self,
                                 const at::Tensor& mat1,
                                 const at::Tensor& mat2,
                                 const at::Scalar& beta,
                                 const at::Scalar& alpha) {
    auto prod = at::mm(mat1.contiguous(), mat2.contiguous());
    double a_val = alpha.toDouble();
    double b_val = beta.toDouble();
    if (a_val != 1.0) prod = prod * a_val;
    if (b_val == 0.0) return prod;
    if (b_val == 1.0) return self + prod;
    return self * b_val + prod;
}

static at::Tensor musa_fp64_addmm(const at::Tensor& self,
                                  const at::Tensor& mat1,
                                  const at::Tensor& mat2,
                                  const at::Scalar& beta,
                                  const at::Scalar& alpha) {
    if (self.scalar_type() == at::kDouble || mat1.scalar_type() == at::kDouble ||
        mat2.scalar_type() == at::kDouble) {
        return run_fp64_addmm(self, mat1, mat2, beta, alpha);
    }
    return call_orig_tensor("aten::addmm", "", self, mat1, mat2, beta, alpha);
}

static at::Tensor& musa_fp64_addmm_out(const at::Tensor& self,
                                       const at::Tensor& mat1,
                                       const at::Tensor& mat2,
                                       const at::Scalar& beta,
                                       const at::Scalar& alpha,
                                       at::Tensor& out) {
    if (self.scalar_type() == at::kDouble || mat1.scalar_type() == at::kDouble ||
        mat2.scalar_type() == at::kDouble || out.scalar_type() == at::kDouble) {
        auto res = run_fp64_addmm(self, mat1, mat2, beta, alpha);
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::addmm", "out", self, mat1, mat2, beta, alpha, out);
}

static at::Tensor musa_fp64_mv(const at::Tensor& self, const at::Tensor& vec) {
    if (self.scalar_type() == at::kDouble || vec.scalar_type() == at::kDouble) {
        return at::mm(self.contiguous(), vec.contiguous().unsqueeze(1)).squeeze(1);
    }
    return call_orig_tensor("aten::mv", "", self, vec);
}

static at::Tensor& musa_fp64_mv_out(const at::Tensor& self, const at::Tensor& vec, at::Tensor& out) {
    if (self.scalar_type() == at::kDouble || vec.scalar_type() == at::kDouble ||
        out.scalar_type() == at::kDouble) {
        auto res = at::mm(self.contiguous(), vec.contiguous().unsqueeze(1)).squeeze(1);
        out.resize_(res.sizes());
        out.copy_(res);
        return out;
    }
    return call_orig_tensor_ref(out, "aten::mv", "out", self, vec, out);
}

// ---------------------------------------------------------------------------
// Registration entry point (called explicitly after torch_musa is imported)
// ---------------------------------------------------------------------------

static bool g_registered = false;
static std::unique_ptr<torch::Library> g_lib;

void register_musa_fp64_ops() {
    if (g_registered) return;
    g_registered = true;

    const std::pair<const char*, const char*> ops_to_save[] = {
        {"aten::sqrt", ""}, {"aten::sqrt", "out"}, {"aten::sqrt_", ""},
        {"aten::rsqrt", ""}, {"aten::rsqrt", "out"}, {"aten::rsqrt_", ""},
        {"aten::exp", ""}, {"aten::exp", "out"}, {"aten::exp_", ""},
        {"aten::log", ""}, {"aten::log", "out"}, {"aten::log_", ""},
        {"aten::tanh", ""}, {"aten::tanh", "out"}, {"aten::tanh_", ""},
        {"aten::tanh_backward", ""}, {"aten::tanh_backward", "grad_input"},
        {"aten::clamp", ""}, {"aten::clamp", "out"}, {"aten::clamp_", ""},
        {"aten::clamp", "Tensor"}, {"aten::clamp", "Tensor_out"}, {"aten::clamp_", "Tensor"},
        {"aten::clamp_min", ""}, {"aten::clamp_min", "out"}, {"aten::clamp_min_", ""},
        {"aten::clamp_min", "Tensor"}, {"aten::clamp_min", "Tensor_out"}, {"aten::clamp_min_", "Tensor"},
        {"aten::clamp_max", ""}, {"aten::clamp_max", "out"}, {"aten::clamp_max_", ""},
        {"aten::clamp_max", "Tensor"}, {"aten::clamp_max", "Tensor_out"}, {"aten::clamp_max_", "Tensor"},
        {"aten::maximum", ""}, {"aten::maximum", "out"},
        {"aten::minimum", ""}, {"aten::minimum", "out"},
        {"aten::div", "Tensor"},
        {"aten::where", "self"}, {"aten::where", "self_out"},
        {"aten::dot", ""}, {"aten::dot", "out"},
        {"aten::mm", ""}, {"aten::mm", "out"},
        {"aten::bmm", ""}, {"aten::bmm", "out"},
        {"aten::addmm", ""}, {"aten::addmm", "out"},
        {"aten::mv", ""}, {"aten::mv", "out"},
    };
    for (const auto& p : ops_to_save) {
        save_orig_kernel(p.first, p.second);
    }

    g_lib = std::make_unique<torch::Library>(
        torch::Library::IMPL, "aten", c10::DispatchKey::PrivateUse1, __FILE__, __LINE__);

    g_lib->impl("sqrt", musa_fp64_sqrt);
    g_lib->impl("sqrt.out", musa_fp64_sqrt_out);
    g_lib->impl("sqrt_", musa_fp64_sqrt_);
    g_lib->impl("rsqrt", musa_fp64_rsqrt);
    g_lib->impl("rsqrt.out", musa_fp64_rsqrt_out);
    g_lib->impl("rsqrt_", musa_fp64_rsqrt_);
    g_lib->impl("exp", musa_fp64_exp);
    g_lib->impl("exp.out", musa_fp64_exp_out);
    g_lib->impl("exp_", musa_fp64_exp_);
    g_lib->impl("log", musa_fp64_log);
    g_lib->impl("log.out", musa_fp64_log_out);
    g_lib->impl("log_", musa_fp64_log_);
    g_lib->impl("tanh", musa_fp64_tanh);
    g_lib->impl("tanh.out", musa_fp64_tanh_out);
    g_lib->impl("tanh_", musa_fp64_tanh_);
    g_lib->impl("tanh_backward", musa_fp64_tanh_backward);
    g_lib->impl("tanh_backward.grad_input", musa_fp64_tanh_backward_out);
    g_lib->impl("clamp", musa_fp64_clamp);
    g_lib->impl("clamp.out", musa_fp64_clamp_out);
    g_lib->impl("clamp_", musa_fp64_clamp_);
    g_lib->impl("clamp.Tensor", musa_fp64_clamp_tensor);
    g_lib->impl("clamp.Tensor_out", musa_fp64_clamp_tensor_out);
    g_lib->impl("clamp_.Tensor", musa_fp64_clamp_tensor_);
    g_lib->impl("clamp_min", musa_fp64_clamp_min);
    g_lib->impl("clamp_min.out", musa_fp64_clamp_min_out);
    g_lib->impl("clamp_min_", musa_fp64_clamp_min_);
    g_lib->impl("clamp_min.Tensor", musa_fp64_clamp_min_tensor);
    g_lib->impl("clamp_min.Tensor_out", musa_fp64_clamp_min_tensor_out);
    g_lib->impl("clamp_min_.Tensor", musa_fp64_clamp_min_tensor_);
    g_lib->impl("clamp_max", musa_fp64_clamp_max);
    g_lib->impl("clamp_max.out", musa_fp64_clamp_max_out);
    g_lib->impl("clamp_max_", musa_fp64_clamp_max_);
    g_lib->impl("clamp_max.Tensor", musa_fp64_clamp_max_tensor);
    g_lib->impl("clamp_max.Tensor_out", musa_fp64_clamp_max_tensor_out);
    g_lib->impl("clamp_max_.Tensor", musa_fp64_clamp_max_tensor_);
    g_lib->impl("maximum", musa_fp64_maximum);
    g_lib->impl("maximum.out", musa_fp64_maximum_out);
    g_lib->impl("minimum", musa_fp64_minimum);
    g_lib->impl("minimum.out", musa_fp64_minimum_out);
    g_lib->impl("div.Tensor", musa_fp64_div_tensor);
    g_lib->impl("where.self", musa_fp64_where);
    g_lib->impl("where.self_out", musa_fp64_where_out);
    g_lib->impl("dot", musa_fp64_dot);
    g_lib->impl("dot.out", musa_fp64_dot_out);
    g_lib->impl("mm", musa_fp64_mm);
    g_lib->impl("mm.out", musa_fp64_mm_out);
    g_lib->impl("bmm", musa_fp64_bmm);
    g_lib->impl("bmm.out", musa_fp64_bmm_out);
    g_lib->impl("addmm", musa_fp64_addmm);
    g_lib->impl("addmm.out", musa_fp64_addmm_out);
    g_lib->impl("mv", musa_fp64_mv);
    g_lib->impl("mv.out", musa_fp64_mv_out);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("register_ops", &register_musa_fp64_ops,
          "Register native MUSA FP64 PrivateUse1 kernels for torchdiffeq");
}
