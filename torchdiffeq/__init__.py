from ._impl._musa_patch import init_musa_backend as _init_musa_backend
_init_musa_backend()

from ._impl import odeint
from ._impl import odeint_adjoint
from ._impl import odeint_event
from ._impl import odeint_dense
__version__ = "0.2.5"
