from torch.nn import Module, Linear, Sequential

from abc import ABC, abstractmethod

class BaseTransferStrat(ABC):
    @abstractmethod
    def apply_transfer_learning(model: Module) -> Module:
        pass

class FreezeAllButHead(BaseTransferStrat):
    
    def apply_transfer_learning(model: Module) -> Module:
        for param in model.parameters():
            param.requires_grad = False
        
        #RESNET
        if hasattr(model, 'fc') and isinstance(model.fc, Linear):
            for param in model.fc.parameters():
                param.requires_grad = True

        #EFFICIENTNET & MOBILENET
        elif hasattr(model, 'classifier'):
            if isinstance(model.classifier, (Linear, Sequential)):
                for param in model.classifier.parameters():
                    param.requires_grad = True

        return model
    



