import torch
import torch.nn as nn
import unittest
import numpy as np
import sys
import os


try:
    from ..utils import TTLoRALinearWrapper_Contraction
    from .supported_layers_grad_samplers_mb import _compute_ttcores_norm_grad_sample 
    from . import autograd_grad_sample_mb as autograd_grad_sample
    from .autograd_grad_sample_mb import _capture_TTLoRAWrapper_activations
    from .autograd_grad_sample_mb import BackwardHookMode
except ImportError:
    print("\nCRITICAL ERROR: Could not import wrapper or hooks.")
    sys.exit(1)

def capture_activations_manual(layer, x):
    """
    This is same function as _capture_TTLoRAWrapper_activations from autograd_grad_sample_mb.py file.
    Manually replicates the logic of _capture_TTLoRAWrapper_activations 
    to create the state inputs for the backward calculation.
    """
    B = x.size(0)
    S = x.size(1) if x.dim() == 3 else 1
    
    # Rebuild TT state exactly like tensorized_multiplication()
    state = x.view(B, S, *layer.m_factors[::-1]).unsqueeze(1).contiguous()
    
    cores = layer.tt_cores
    p = len(layer.m_factors)
    q = len(layer.n_factors)

    # stored[0] is original input
    stored = [x.detach().contiguous()]
    
    # Process INPUT factors
    for i in range(p):
        stored.append(state.detach().contiguous())
        state = torch.einsum('b r ... m, r m a -> b a ...', state, cores[i])

    # Process OUTPUT factors
    for l in range(q):
        stored.append(state.detach().contiguous())
        state = torch.einsum('b r ... , r n a -> b a ... n', state, cores[p + l])
        
    return tuple(stored)

class TestManualGradLogic(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Dimensions
        self.B = 2
        self.S = 2
        self.m_factors = [2,2] 
        self.n_factors = [3,3] 
        self.tt_shape = self.m_factors + self.n_factors
        self.rank_val = 2
        self.tt_rank = [1] + [self.rank_val] * (len(self.tt_shape) - 1) + [1]
        # self.tt_rank = [1,2,3,4,5,6,7,1]
        
        self.in_features = np.prod(self.m_factors)
        self.out_features = np.prod(self.n_factors)

        # Model Init
        self.base_layer = nn.Linear(self.in_features, self.out_features)
        self.model = TTLoRALinearWrapper_Contraction(
            module=self.base_layer,
            tt_shape=self.tt_shape,
            tt_rank=self.tt_rank,
            alpha=16.0,
            m_factors=self.m_factors,
            n_factors=self.n_factors,
            device=self.device,
            init_choice="direct_init"
        ).to(self.device)

        print("Adapted Model:\n", self.model)

        # Ensure Cores require Grad
        for core in self.model.tt_cores:
            core.requires_grad = True

    def test_custom_logic_vs_autograd(self):
        print(f"\n=== Testing Manual Logic vs Autograd on {self.device} ===")

        # 1. Prepare Data
        x = torch.randn(self.B, self.S, self.in_features, device=self.device, requires_grad=True)
        target = torch.randint(0, self.out_features, (self.B, self.S), device=self.device)
        
        print("\nInput X Shape:", x.shape)
        print("\nTarge Shape:", target.shape)
        # Use Sum reduction so Autograd Grad == Sum(Per-Sample Grads)
        criterion = nn.CrossEntropyLoss(reduction='sum')

        # -------------------------------------------------------------
        # STEP 1: STANDARD AUTOGRAD & ARTIFACT CAPTURE
        # -------------------------------------------------------------
        self.model.zero_grad()
        
        # A. Capture Activations during Forward
        activations_tuple = capture_activations_manual(self.model, x)
        # y=()
        # activations_tuple = _capture_TTLoRAWrapper_activations(self.model, x, y)
        print("\n=== Activations Tuple Shapes ===")
        for idx, act in enumerate(activations_tuple):
            if idx == 0:
                print(f"Index {idx} (Original Input): {act.shape}")
            else:
                print(f"Index {idx} (Intermediate State): {act.shape}")
        print("================================\n")
        # Standard Forward
        pred = self.model(x)
        print("Output Vector Shape:",pred.shape)

        # Instead of a backward hook, we explicitly ask PyTorch to keep 
        # the gradient of this tensor (dL/dPred), which IS dY.
        pred.retain_grad()
        
        # Calculate Loss
        loss = criterion(pred.view(-1, self.out_features), target.view(-1))
        
        # Backward (Computes param.grad AND populates pred.grad)
        loss.backward()
        
        # Store Ground Truth Gradients
        grads_ground_truth = [p.grad.clone() for p in self.model.tt_cores]
        print("================================\n")
        
        # Capture dY directly from the tensor
        if pred.grad is None:
            self.fail("pred.grad is None. Gradients did not flow back to output tensor.")
            
        dY = pred.grad.detach()
        backprops_tuple = (dY,)
        # print("\n Gradient of loss w.r.t ouput", dY)

        print(f"Loss: {loss.item():.4f}")
        print("Autograd Backward complete. Gradients captured.")

        # -------------------------------------------------------------
        # STEP 2: EXECUTE CUSTOM LOGIC MANUALLY
        # -------------------------------------------------------------
        print("Executing custom _compute_ttcores_norm_grad_sample manually...")
        
        # Ensure mode is standard (not ghost)
        autograd_grad_sample.set_hooks_mode(BackwardHookMode.default)
        self.model.zero_grad()
        
        # CALL YOUR FUNCTION
        _compute_ttcores_norm_grad_sample(
            self.model, 
            activations_tuple, 
            backprops_tuple
        )

        # -------------------------------------------------------------
        # STEP 3: COMPARISON
        # -------------------------------------------------------------
        print("\n=== Verification Results ===")
        all_passed = True
        
        for i, core in enumerate(self.model.tt_cores):
            # if not hasattr(core, 'grad_sample'):
            #     print(f"Core {i}: [FAIL] No .grad_sample attribute generated.")
            #     all_passed = False
            #     continue
            
            # Sum the per-sample gradients
            print(f"\n Core{i}:")
            # print("Custom grad sample: ", core.grad_sample.sum(dim=0))
            # per_sample_norm = core.norm_sample * activation_norms[i]

            ##Make sure to turn is_
            print("Custom grad per batch: ", core.grad_sample.sum(dim=0))
            print("Original grad per batch: ", grads_ground_truth[i])
            print("Custom grad norm: ", core.grad_sample.sum(dim=0).norm())
            print("Original grad norm: ", grads_ground_truth[i].norm())
            # is_matching = torch.allclose(custom_accumulated_grad, grads_ground_truth[i], atol=1e-4)
            # print(f"Do they match? {is_matching}")
       
            # print("Custom norm sample: ",core.norm_sample)
            # print("Original norm sample: ", grads_ground_truth[i])
        #     custom_grad_sum = core.grad_sample.sum(dim=0)
        #     true_grad = grads_ground_truth[i]
            
        #     # 1. Compare Norms
        #     # norm_custom = custom_grad_sum.norm().item()
        #     norm_custom = core.norm_sample.norm().item()
        #     print(f"Parameter keys: {core.__dict__.keys()}")
        #     norm_true = true_grad.norm().item()
            
        #     # 2. Compare Values
        #     is_close = torch.allclose(custom_grad_sum, true_grad, atol=1e-4, rtol=1e-3)
        #     diff = (custom_grad_sum - true_grad).abs().max().item()
        #     # is_close = True
        #     if is_close:
        #         print(f"Core {i}: [PASS] \n norm_custom :{norm_custom} = true norm :{norm_true} \ncustom_grad:{custom_grad_sum.sum(dim=0)} = true_grad :{true_grad.sum(dim=0)}")
                
        #     else:
        #         print(f"Core {i}: [FAIL] Mismatch")
        #         print(f"  > True Norm:   {norm_true:.6f}")
        #         print(f"  > Custom Norm: {norm_custom:.6f}")
        #         print(f"  > Max Diff:    {diff:.6f}")
        #         all_passed = False
                
        # if all_passed:
        #     print("\nSUCCESS: Custom gradient calculation logic is mathematically correct.")
        # else:
        #     print("\nFAILURE: The custom logic does not match Autograd.")

if __name__ == '__main__':
    unittest.main()