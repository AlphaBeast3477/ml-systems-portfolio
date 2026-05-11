import torch
import torchvision
import torchvision.transforms as transforms
from aimet_torch.quantsim import QuantizationSimModel
from build_resnet18_cifar10 import ResNet18, test
from aimet_common.defs import QuantScheme
from aimet_torch.batch_norm_fold import fold_all_batch_norms
from aimet_torch.cross_layer_equalization import equalize_model
from aimet_torch.adaround.adaround_weight import Adaround, AdaroundParameters

def crush():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # --- 1. SETUP DATA ---
    # We need the training transform for AdaRound's calibration
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    # AdaRound needs a data loader to draw batches from
    adaround_loader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False)

    # --- 2. LOAD MODEL ---
    model = ResNet18().to(device)
    try:
        model.load_state_dict(torch.load('resnet18_cifar10.pth', map_location=device))
        print("✅ FP32 Weights Loaded.")
    except Exception as e:
        print(f"❌ Load failed: {e}")
        return

    model.eval()

    # --- 3. ANALYSTICAL STEPS (Commented for Raw Test) ---
    # fold_all_batch_norms(model, input_shapes=(1, 3, 32, 32))
    # equalize_model(model, input_shapes=(1, 3, 32, 32))

    dummy_input = torch.randn(1, 3, 32, 32).to(device)

    # --- 4. ADAROUND OPTIMIZATION ---
    print("Starting AdaRound (Raw)...")
    # We use 1 batch for speed, 10 iterations per layer for this first contact
    params = AdaroundParameters(data_loader=adaround_loader, num_batches=1, default_num_iterations=10)

    # This creates the optimized weights and saves encodings to a file
    ada_model = Adaround.apply_adaround(model, dummy_input, params, 
                                        path="./", filename_prefix="adaround",
                                        default_param_bw=4, 
                                        default_quant_scheme=QuantScheme.post_training_tf_enhanced)

    # --- 5. CREATE SIMULATION ---
    sim = QuantizationSimModel(model=ada_model, dummy_input=dummy_input, 
                               default_output_bw=4, default_param_bw=4,
                               quant_scheme=QuantScheme.post_training_tf_enhanced)

    # Apply the specialized encodings AdaRound found
    sim.set_and_freeze_param_encodings(encoding_path="./adaround")

    # Final calibration for activations
    def calibrate(m, args):
        m(torch.randn(10, 3, 32, 32).to(device))

    print("Finalizing 4-bit Squeeze...")
    sim.compute_encodings(calibrate, None)
    
    # --- 6. THE REVEAL ---
    criterion = torch.nn.CrossEntropyLoss()
    
    print("\n--- THE REVEAL ---")
    print("Testing Original FP32 Model...")
    test(0, model, testloader, criterion, device)
    
    print("Testing Raw AdaRound 4-bit Model...")
    test(0, sim.model, testloader, criterion, device)

if __name__ == "__main__":
    crush()