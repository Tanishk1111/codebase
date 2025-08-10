from abc import ABC, abstractmethod

class BaseAugmentation(ABC):
    name : str = "BaseAugmentation"
    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def apply(self):
        pass
