"""Controllers of the former execution engine, which only the tests run."""


def register_controller(controller: type) -> type:
    """Leave the registry of the package unchanged: ``LegacyControllerRouter`` places these controllers itself."""
    return controller
