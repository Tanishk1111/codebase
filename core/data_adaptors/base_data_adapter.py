from abc import ABC, abstractmethod

from spatx_core.core.data import DataPoint

class BaseDataAdapter(ABC):
    name = 'Unnamed Adapter'

    @abstractmethod
    def __init__(self):
        pass
    
    @abstractmethod
    def __getitem__(self, idx) -> DataPoint:
        '''
        Should be implemented to return a data point in a format the the standard Data class requires
        '''
    
    @abstractmethod
    def __len__(self):
        '''
        Should be implemented to return the length of data in a format the the standard Data class requires
        '''