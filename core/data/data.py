import warnings

from spatx_core.core.data_adaptors import BaseDataAdapter
from spatx_core.core.data import DataPoint
class Data:
    '''
    This is the standard data class that standardizes the data format of spatial transcriptomics data, for any model
    classes which inherit from torch.utils.data.Dataset can use this class to retrieve data in a standard format, and provide it to the model in a format that the model expects.
    The valid data format expected from the Adapter is:
        length : an integer
        data point dictionary:
            - a image patch path
            - x coordinate
            - y coordinate
            - arr[gene_id, expression level]
    '''
    def __init__(self, adapter: BaseDataAdapter):
        self.adapter = adapter
        if not self._validate_adaptor():
            raise ValueError(f"The Adaptor : {self.adapter.name} is not returning a standard data point")
    
    def __getitem__(self, idx) -> DataPoint:
        # Delegate to adapter for actual data loading
        return self.adapter[idx]
    
    def __len__(self):
        return len(self.adapter)
    

    def _validate_adaptor(self):
        '''
        Function to check weather the adapter's __get_item__ returns the data in a format which is standardised here
        '''
        if len(self.adapter) > 0:
             if isinstance(self.adapter[0], DataPoint):
                return self.adapter[0].validate_datapoint(adapter_name= self.adapter.name)
             return False
        warnings.warn(f"The Current Data Adaptor: {self.adapter.name} is providing zero data length", UserWarning)