class SchedulerCapability:
    """
    Represents permission to execute trusted internal scheduler operations.

    Instances should be created only by the application's
    trusted dependency-wiring layer.
    """

    __slots__ = ()