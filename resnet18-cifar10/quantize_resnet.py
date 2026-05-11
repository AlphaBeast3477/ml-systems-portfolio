import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
from aimet_torch.quantsim import QuantizationSimModel
from aimet_torch.cross_layer_equalization import equalize_model
import numpy as np

def get_cifar10_loader():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
    ])
    dataset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    return torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)

# This is the "EYES" for the Quantization process
def calibration_function(model, args):
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = args
    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            model(images.to(device))
            if i >= 10: break  # 10 batches is plenty for PTQ

def eval_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return 100.0 * correct / total

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- 1. MODEL MODIFICATION LOGIC ---
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 10)
    
    # --- 2. LOAD YOUR 95% PROGRESS ---
    model.load_state_dict(torch.load('best_model.pth'))
    model.to(device)
    model.eval()
    print("95% Model Loaded Successfully!")

    # --- 3. CROSS LAYER EQUALIZATION ---
    # Balances the weights so 8-bit doesn't crush them
    print("Applying CLE...")
    dummy_input = torch.randn(1, 3, 32, 32).to(device)
    # Most AIMET versions now take (model, dummy_input)
    equalize_model(model, input_shapes=[(1, 3, 32, 32)])

    # --- 4. START THE 8-BIT SIMULATION ---
    sim = QuantizationSimModel(model, 
                               dummy_input=dummy_input,
                               default_output_bw=8, 
                               default_param_bw=8)

    # --- 5. CALIBRATE ---
    # This maps the decimals to 8-bit buckets using real data
    train_loader = get_cifar10_loader()
    sim.compute_encodings(forward_pass_callback=calibration_function, 
                       forward_pass_callback_args=train_loader)

    # --- 6. EVALUATE THE 8-BIT PERFORMANCE ---
    print("Evaluating Quantized Model...")
    
    # We need the test loader for an unbiased score
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
    ])
    test_dataset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=False)

    quant_acc = eval_accuracy(sim.model, test_loader, device)
    print(f"Quantized Test Accuracy: {quant_acc:.2f}%")
    print(f"Accuracy Drop: {95.1 - quant_acc:.2f}%")

    # --- 7. EXPORT ---
    print("Exporting model...")
    # Move everything to CPU for a clean export
    sim.model.cpu()
    dummy_input = dummy_input.cpu()
    
    # Use the newer export method suggested by the warning or stick to this fix:
    sim.export(path='./', filename_prefix='resnet18_quantized', dummy_input=dummy_input)
    print("Quantized model saved!")

    # Load one batch from your test_loader
    images, _ = next(iter(test_loader))
    # Convert to numpy and save as a .raw file
    img_data = images[0].numpy().astype(np.float32)
    img_data.tofile("input_0.raw")

    # Create the input_list.txt (The "map" for the converter)
    with open("input_list.txt", "w") as f:
        f.write("input_0.raw")

    test_input = torch.from_numpy(img_data)
    final_input = torch.unsqueeze(test_input,0)
    print(sim.model(final_input))

if __name__ == "__main__":
    main()