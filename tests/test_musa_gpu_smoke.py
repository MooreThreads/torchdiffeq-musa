"""Minimal GPU smoke test for torchdiffeq covering core ODE solvers (forward + backward/adjoint).

Supports both CUDA (NVIDIA A100 reference) and MUSA (Moore Threads MTT S5000 via torch_musa).
"""

import os
import sys
import unittest
import torch
import torchdiffeq


def _detect_gpu_device():
    forced = os.environ.get("MUSA_TEST_DEVICE")
    if forced:
        return torch.device(forced)
    try:
        import torch_musa  # noqa: F401
        if hasattr(torch, "musa") and torch.musa.is_available():
            return torch.device("musa")
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    raise RuntimeError("No GPU device available (neither MUSA nor CUDA).")


class _LinearODE(torch.nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        torch.manual_seed(0)
        u = torch.randn(dim, dim) * 0.1
        a = 2 * u - (u + u.transpose(0, 1))
        self.A = torch.nn.Parameter(a)

    def forward(self, t, y):
        return torch.matmul(y, self.A.transpose(0, 1))


class _NeuralODEFunc(torch.nn.Module):
    def __init__(self, dim=16, hidden=32):
        super().__init__()
        torch.manual_seed(42)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, dim),
        )

    def forward(self, t, y):
        return self.net(y)


class _ConstantODE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(0.2))
        self.b = torch.nn.Parameter(torch.tensor(3.0))

    def forward(self, t, y):
        return self.a + (y - (self.a * t + self.b)) ** 5

    def y_exact(self, t):
        return self.a * t + self.b


class TestTorchdiffeqGPUSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = _detect_gpu_device()
        print(f"\n[musa_gpu_smoke] Running on device: {cls.device}", file=sys.stderr)

    def test_fixed_and_adaptive_forward_accuracy(self):
        """Verify forward integration accuracy on GPU for fixed and adaptive solvers."""
        for dtype, tol in ((torch.float32, 1e-4), (torch.float64, 1e-6)):
            f = _ConstantODE().to(device=self.device, dtype=dtype)
            t = torch.linspace(1.0, 5.0, 8, device=self.device, dtype=torch.float64)
            sol = f.y_exact(t).to(dtype)
            y0 = sol[0].detach().clone()

            for method, options in (
                ("euler", {"step_size": 0.05}),
                ("midpoint", {"step_size": 0.1}),
                ("rk4", {"step_size": 0.2}),
                ("dopri5", {}),
                ("bosh3", {}),
                ("adaptive_heun", {}),
                ("tsit5", {}),
            ):
                with self.subTest(dtype=dtype, method=method):
                    y_pred = torchdiffeq.odeint(f, y0, t, method=method, options=options)
                    self.assertEqual(y_pred.device.type, self.device.type)
                    self.assertTrue(torch.isfinite(y_pred).all())
                    max_err = (y_pred - sol).abs().max().item()
                    self.assertLess(max_err, tol)

    def test_neural_ode_forward_and_backward(self):
        """Verify neural ODE forward and standard autograd backward on GPU."""
        func = _NeuralODEFunc(dim=16, hidden=32).to(self.device)
        torch.manual_seed(1)
        y0 = torch.randn(8, 16, device=self.device, requires_grad=True)
        t = torch.linspace(0.0, 1.0, 5, device=self.device)

        for method in ("rk4", "dopri5"):
            with self.subTest(method=method):
                func.zero_grad()
                y0_in = y0.detach().clone().requires_grad_(True)
                ys = torchdiffeq.odeint(func, y0_in, t, method=method)
                self.assertEqual(ys.shape, (5, 8, 16))
                self.assertEqual(ys.device.type, self.device.type)
                loss = ys[-1].pow(2).mean()
                loss.backward()
                self.assertIsNotNone(y0_in.grad)
                self.assertTrue(torch.isfinite(y0_in.grad).all())
                for p in func.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_adjoint_matches_odeint_gradients(self):
        """Verify odeint_adjoint gradients match odeint gradients on GPU."""
        f = _LinearODE(dim=8).to(device=self.device, dtype=torch.float64)
        torch.manual_seed(2)
        y0 = torch.randn(4, 8, device=self.device, dtype=torch.float64, requires_grad=True)
        t = torch.linspace(0.0, 2.0, 6, device=self.device, dtype=torch.float64, requires_grad=True)

        ys = torchdiffeq.odeint(f, y0, t, method="dopri5", rtol=1e-7, atol=1e-9)
        torch.manual_seed(3)
        grad_ys = torch.randn_like(ys)
        ys.backward(grad_ys)

        reg_y0_grad = y0.grad.clone()
        reg_t_grad = t.grad.clone()
        reg_a_grad = f.A.grad.clone()

        y0.grad.zero_()
        t.grad.zero_()
        f.A.grad.zero_()

        ys_adj = torchdiffeq.odeint_adjoint(f, y0, t, method="dopri5", rtol=1e-7, atol=1e-9)
        ys_adj.backward(grad_ys)

        self.assertLess((reg_y0_grad - y0.grad).abs().max().item(), 1e-4)
        self.assertLess((reg_t_grad - t.grad).abs().max().item(), 1e-4)
        self.assertLess((reg_a_grad - f.A.grad).abs().max().item(), 1e-4)

    def test_tuple_state_and_event_handling(self):
        """Verify tuple-state odeint and event_fn root finding on GPU."""
        f = _ConstantODE().to(device=self.device, dtype=torch.float64)
        t = torch.linspace(1.0, 5.0, 6, device=self.device, dtype=torch.float64)
        sol = f.y_exact(t)
        y0 = sol[0].detach().clone()

        tuple_f = lambda _t, y: (f(_t, y[0]), f(_t, y[1]))
        y_tup = torchdiffeq.odeint(tuple_f, (y0, y0), t, method="dopri5")
        self.assertLess((y_tup[0] - sol).abs().max().item(), 1e-6)
        self.assertLess((y_tup[1] - sol).abs().max().item(), 1e-6)

        def event_fn(_t, y):
            return torch.sum(y - sol[2])

        t_ev, y_ev = torchdiffeq.odeint(f, y0, t[0:2], event_fn=event_fn, method="dopri5")
        self.assertLess(((t_ev - t[2]) / t[2]).abs().item(), 1e-4)
        self.assertLess(((y_ev[-1] - sol[2]) / sol[2]).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
