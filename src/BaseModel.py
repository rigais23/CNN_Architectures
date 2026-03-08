import torch
import math
import time
import os
import numpy as np
import pandas as pd
from torchvision.models import get_model
from torch.nn import Linear, Sequential, Dropout, ReLU
from sklearn.metrics import average_precision_score, confusion_matrix
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda.amp import GradScaler
from torch import autocast
from config import DECISION_THRESHOLD, PER_CLASS_THRESHOLD

def build_model(model_name, weights, num_classes=20, use_mlp = False):
    model = get_model(model_name.value, weights=weights)
    if hasattr(model, 'fc'):
        in_features = model.fc.in_features

        if use_mlp:
            hidden_dim = in_features // 2
            model.fc = Sequential(
                Linear(in_features, hidden_dim), 
                ReLU(),
                Dropout(0.5),
                Linear(hidden_dim, num_classes)
            )
        else:  
            model.fc = Linear(in_features, num_classes)
    else:
        in_features = model.classifier[-1].in_features
        if use_mlp:
            hidden_dim = in_features // 2
            model.classifier[-1] = Sequential(
                Linear(in_features, hidden_dim), 
                ReLU(),
                Dropout(0.5),
                Linear(hidden_dim, num_classes)
            )
        else:  
            model.classifier[-1] = Linear(in_features, num_classes)
    return model

def get_backbone_blocks(model):
    if hasattr(model, "layer4"):
        return [model.layer4, model.layer3, model.layer2,]

    elif hasattr(model, "features"):
        blocks = list(model.features.children())
        return blocks[2:][::-1]
    

class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = torch.nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        
        pt = torch.exp(-bce_loss) 
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)   
        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
    

class BaseModel:
    def __init__(self, model_type, weights, num_classes, lr=1e-3, use_mlp = False, type_loss='BCE'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(model_type, weights=weights, num_classes=num_classes, use_mlp=use_mlp).to(self.device)
        self.backbone_blocks = get_backbone_blocks(self.model)
        self.currently_unfrozen = 0
        self.lr = lr
        self.use_mlp = use_mlp
        self.scaler = GradScaler()
        
        if type_loss == 'BCE':
            self.loss_function = torch.nn.BCEWithLogitsLoss()
        
        elif type_loss == 'focal':
            self.loss_function = FocalLoss(alpha=0.25, gamma=2.0)
        
        elif type_loss == 'weighted_bce':
            # Computed weights based on the class distribution in the training set (from data_analysis.ipynb)
            weights = np.array([22.620309829711914, 27.3819637298584, 20.1462459564209, 30.750741958618164, 
                       20.747966766357422, 36.80918884277344, 11.938331604003906, 14.946349143981934, 
                       11.573443412780762, 49.710899353027344, 23.654376983642578, 12.0170316696167, 
                       31.822086334228516, 27.68632698059082, 0.7797737717628479, 26.3657283782959, 
                       45.120689392089844, 22.991031646728516, 28.55801010131836, 25.616914749145508])
            
            smoothed_weights = np.sqrt(weights) 

            print(f"The normalized weights are: \n{smoothed_weights}")

            self.loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(smoothed_weights).to(self.device))

        self.optimizer = self._build_optimizer(lr)
        self.lr_scheduler = None
        self.history_results = []
        
        self.ap_per_class = None
        self.mAP = None
        self.confusion_matrices = None
        self.inference_time = None
        # Size in MB based on 4 bytes per parameter (float32)
        self.model_size = sum(p.numel() for p in self.model.parameters() if p.requires_grad) * 4 / np.square(1024)

    def __lr_lambda(self, step, warmup_steps, total_steps):
        if warmup_steps == 0:
            return 1.0
    
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        
        if total_steps == warmup_steps:
            return 1.0
        
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    def _build_learning_rate_scheduler(self, epochs ,steps_per_epoch, warmup_epochs:int = 3):
        warmup_steps = warmup_epochs * steps_per_epoch
        total_steps = epochs * steps_per_epoch
        self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda=lambda x : self.__lr_lambda(x, warmup_steps, total_steps))

    def _build_optimizer(self, lr):
        if isinstance(lr, list):
            params = [
                {
                    'params': filter(lambda p: p.requires_grad, block.parameters()), 
                    'lr': lr[idx]
                } 
                for idx, block in enumerate(list(self.model.children()))
            ]
            base_lr = self.lr #for the non-specified layers set the learning rate in the __init__ function
        else:
            params = filter(lambda p: p.requires_grad, self.model.parameters())
            base_lr = lr

        return torch.optim.Adam(params, lr=base_lr)

    def freeze_backbone(self, lr=1e-3):
        for name, param in self.model.named_parameters():
            if "fc" not in name and "classifier" not in name:
                param.requires_grad = False
        self.optimizer = self._build_optimizer(lr)

    def _unfreeze_next_block(self, lr=1e-4):
        if self.currently_unfrozen >= len(self.backbone_blocks):
            return
        
        block = self.backbone_blocks[self.currently_unfrozen]

        for param in block.parameters():
            param.requires_grad = True

        self.currently_unfrozen += 1
        self.optimizer = self._build_optimizer(lr)

        print(f"Unfroze block {self.currently_unfrozen}/{len(self.backbone_blocks)}")

    def get_results(self, target, predictions, per_class_thres=False, verbose = True):
        ap_per_class = []
        cm = {}
        for i in range(target.shape[1]):
            if target[:, i].sum() == 0:
                continue
            ap = average_precision_score(target[:, i], predictions[:, i])
            ap_per_class.append(ap)
            if not per_class_thres:
                predictions[:, i] = predictions[:, i] > DECISION_THRESHOLD
            else:
                predictions[:, i] = predictions[:, i] > PER_CLASS_THRESHOLD[i]
            cm[i] = confusion_matrix(target[:,i], predictions[:,i])
        
        self.ap_per_class = ap_per_class
        self.mAP = np.mean(ap_per_class)
        self.confusion_matrices = cm
        
        if verbose:
            print("\n--- Test Metrics ---")
            print(f"mAP: {self.mAP:.4f}")
            print(f"Inference Time (ms/image): {self.inference_time:.2f}")
            print(f"Model Size (MB): {self.model_size:.2f}")
            print("Confusion Matrices (per class):")
            for i in range(len(self.confusion_matrices)):
                print(f"Class {i}:")
                print(self.confusion_matrices[i])

    def train(self, train_loader, val_loader=None, epochs=20, patience=5, 
                unfreeze_every=None, warmup=None, save_history = True, use_mixed_precision=False, per_class_thres = False):
        if len(train_loader) == 0:
            raise ValueError("Training loader is empty.")

        best_val_loss = float("inf")
        remaining_patience = patience
        steps = len(train_loader)
        if warmup is not None:
            self._build_learning_rate_scheduler(epochs=epochs, steps_per_epoch=steps, warmup_epochs=warmup)

        for epoch in range(epochs):
            if unfreeze_every is not None and epoch > 0:
                if epoch % unfreeze_every == 0:
                    self._unfreeze_next_block()

            self.model.train()
            running_loss = 0.0
            for step, (X, Y) in enumerate(train_loader):
                X, Y = X.to(self.device), Y.to(self.device)

                self.optimizer.zero_grad()

                if not use_mixed_precision:
                    outputs = self.model(X)
                    loss = self.loss_function(outputs, Y)
                    loss.backward()
                    self.optimizer.step()
                else:
                    with autocast(device_type=self.device.type):
                        outputs = self.model(X)
                        loss = self.loss_function(outputs, Y)
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                
                if warmup is not None:
                    self.lr_scheduler.step()
                    # Uncomment for debugging purposes
                    # lr = self.optimizer.param_groups[0]["lr"]
                    # print(f"[LR CHECK] step={step} lr={lr:.8f}") 

                running_loss += loss.item()
                print(f"Epoch {epoch+1} Step {step+1}/{steps} - Loss: {loss.item():.4f}")

            avg_loss = running_loss / steps
            print(f"Finished Epoch {epoch+1}/{epochs} - Avg Loss: {avg_loss:.4f}")
            
            if save_history:
                self.test(train_loader, verbose = False, per_class_thres=per_class_thres)

                results = {
                    "mAP": f'{self.mAP:.4f}',
                    "Average Precision": [f'{ap:.4f}' for ap in self.ap_per_class],
                    "True Positives": [self.confusion_matrices[i][1, 1] for i in range(len(self.ap_per_class))],
                    "False Negatives": [self.confusion_matrices[i][1, 0] for i in range(len(self.ap_per_class))],
                    "False Positives": [self.confusion_matrices[i][0, 1] for i in range(len(self.ap_per_class))],
                    "True Negatives": [self.confusion_matrices[i][0, 0] for i in range(len(self.ap_per_class))],
                    "Average loss": f'{avg_loss:.4f}'
                }

                self.history_results.append(results)

            if (val_loader is not None) and (patience is not None):
                val_loss = self.test(val_loader, return_loss=True, verbose=False)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    remaining_patience = patience
                else:
                    if math.isnan(avg_loss):
                        print("Early stopping triggered due to NaN loss.")
                        break
                    remaining_patience -= 1
                    if remaining_patience == 0:
                        print("Early stopping triggered.")
                        break

    def test(self, test_loader, return_loss = False, verbose = True, per_class_thres = False):
        if len(test_loader) == 0:
            raise ValueError("Test loader is empty.")

        self.model.eval()
        all_targets = []
        all_preds = []
        begin = time.perf_counter()

        running_loss = 0.0

        steps = len(test_loader)

        with torch.no_grad():
            for X, Y in test_loader:
                X = X.to(self.device)
                logits = self.model(X)

                if return_loss:
                    Y = Y.to(self.device)
                    loss = self.loss_function(logits, Y)
                    running_loss += loss.item()

                probs = torch.sigmoid(logits).cpu().numpy()
                Y = Y.cpu().numpy()

                all_preds.append(probs)
                all_targets.append(Y)

            if return_loss:
                avg_loss = running_loss / steps

        all_preds = np.vstack(all_preds)
        all_targets = np.vstack(all_targets)
        end = time.perf_counter()        
        total_time = end - begin
        self.inference_time = (total_time * 1000)/ all_targets.shape[0]
        
        self.get_results(all_targets, all_preds, verbose = verbose, per_class_thres=per_class_thres)

        if return_loss:
            return avg_loss

        
    def save_results(self, network_name, num_epochs):
        network_dir = os.path.join("results", network_name, num_epochs)
        os.makedirs(network_dir, exist_ok=True)

        results_per_class = {
            "class_index": list(range(len(self.ap_per_class))),
            "Average Precision (AP)": [f'{ap:.4f}' for ap in self.ap_per_class],
            "True Positives": [self.confusion_matrices[i][1, 1] for i in range(len(self.ap_per_class))],
            "False Negatives": [self.confusion_matrices[i][1, 0] for i in range(len(self.ap_per_class))],
            "False Positives": [self.confusion_matrices[i][0, 1] for i in range(len(self.ap_per_class))],
            "True Negatives": [self.confusion_matrices[i][0, 0] for i in range(len(self.ap_per_class))],
        }

        df_class = pd.DataFrame(results_per_class)
        df_class.to_csv(os.path.join(network_dir, "results_per_class.csv"), index=False)

        general_results = {
            "mAP": f'{self.mAP:.4f}',
            "Inference Time (ms/image)": f'{self.inference_time:.2f}',
            "Model Size (MB)": f'{self.model_size:.2f}'
        }

        df_gen = pd.DataFrame([general_results])
        df_gen.to_csv(os.path.join(network_dir, "general_results.csv"), index=False)


    def save_history(self, network_name, num_epochs):
        network_dir = os.path.join("results", network_name, num_epochs)
        os.makedirs(network_dir, exist_ok=True)

        map_history = {
            'epoch': list(range(len(self.history_results))),
            'mAP': [self.history_results[i]['mAP'] for i in range(len(self.history_results))],
            'loss': [self.history_results[i]['Average loss'] for i in range(len(self.history_results))]
        }

        ap_per_class_history = {
            'epoch': list(range(len(self.history_results)))
        }

        for i in range(len(self.ap_per_class)):
            ap_per_class_history[f'ap_{i}'] = [
                self.history_results[j]['Average Precision'][i]
                for j in range(len(self.history_results))
            ]

        ds_map = pd.DataFrame(map_history)
        ds_ap = pd.DataFrame(ap_per_class_history)

        ds_map.to_csv(os.path.join(network_dir, "training_mAP_history.csv"), index=False)
        ds_ap.to_csv(os.path.join(network_dir, "training_AP_per_class_history.csv"), index=False)

