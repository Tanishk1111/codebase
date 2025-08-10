from abc import ABC, abstractmethod

class BaseAugmentation(ABC):
    name : str = "BaseAugmentation"

    @abstractmethod
    def apply(self, image):
        pass
