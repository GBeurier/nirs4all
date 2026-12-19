"""Private controller registry for reproducing historical execution in tests."""

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.models.base_model import BaseModelController
from nirs4all.controllers.models.meta_model import MetaModelController as RegisteredMeta
from nirs4all.controllers.models.residual_model import ResidualModelController as RegisteredResidual
from nirs4all.controllers.models.sklearn_model import SklearnModelController as RegisteredSklearn
from nirs4all.pipeline.steps.router import ControllerRouter
from tests._legacy_model import LegacyBaseModelController, MetaModelController, SklearnModelController
from tests._legacy_residual import ResidualModelController
from tests._legacy_splitters import legacy_splitter


def _witness(controller: type[OperatorController]) -> type[OperatorController]:
    if controller is RegisteredResidual:
        return ResidualModelController
    if controller is RegisteredMeta:
        return MetaModelController
    if controller is RegisteredSklearn:
        return SklearnModelController
    if issubclass(controller, BaseModelController):
        # Share the real backend primitives, with a private fold loop
        # that uses each framework's preferred layout.
        return type(controller.__name__, (controller, LegacyBaseModelController), {})
    return legacy_splitter(controller)


class LegacyControllerRouter(ControllerRouter):
    """Use a private registry without changing controller discovery in production."""

    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        self.registry = [_witness(controller) for controller in self.registry]
