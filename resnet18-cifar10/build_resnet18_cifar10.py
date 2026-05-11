import torch.nn as nn
import torch.optim as optim
import torch
import torchvision
import torchvision.transforms as transforms

# --- 1. DATA AUGMENTATION (The Generalization Policy) ---
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), # Average and SD for R,G,B values
])

# (Standard normalization values for CIFAR-10)
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

# --- 2. THE ARCHITECTURE (My Implementation) ---

class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        
        # First Convolutional Layer
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        # Second Convolutional Layer
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # The Projection Shortcut (to fix shape if stride > 1)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        identity = x
        
        # LEARNED PATH: x -> conv1 -> bn1 -> relu -> conv2 -> bn2
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        identity = self.shortcut(identity)

        out += identity

        return self.relu(out)
    
class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64

        # 1. THE STEM: Optimized for CIFAR-10 (32x32)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # 2. THE STAGES: 2 blocks per layer
        self.layer1 = self._make_layer(block, 64,  num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # 3. THE EXIT
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes # UPDATE THE TRACKER
        return nn.Sequential(*layers)

    def forward(self, x):
        # Path: Stem -> Layers 1-4 -> AvgPool -> Flatten -> Linear

        # Entry Stem
        out = self.relu(self.bn1(self.conv1(x)))

        # 4 stages
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        # Global Average Pool
        out = self.avgpool(out)

        #Flatter for linear layer
        out = out.view(out.size(0), -1) # FLATTEN

        #Final Prediction
        out = self.linear(out)
        return out

# --- 3. DEFINING HELPER FOR RESNET ARCHITECTURE ---
def ResNet18():
    # BasicBlock is the class you wrote
    # [2, 2, 2, 2] is the number of blocks per stage for ResNet-18
    return ResNet(BasicBlock, [2, 2, 2, 2])

# --- 4. TRAINING THE MODEL ---
def train(epoch, model, trainloader, optimizer, criterion, device):
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    acc = 100.*correct/total
    print(f'Train Epoch: {epoch} | Loss: {train_loss/(batch_idx+1):.3f} | Acc: {acc:.2f}%')

# --- 5. TESTING THE ACCURACY ---
def test(epoch, model, testloader, criterion, device):
    model.eval()  # CRITICAL: Sets dropout and batchnorm to eval mode
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():  # CRITICAL: Stops gradient calculation (saves memory)
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    acc = 100.*correct/total
    print(f'Test Epoch: {epoch} | Loss: {test_loss/(batch_idx+1):.3f} | Acc: {acc:.2f}%')
    return acc

# --- 6. THE MAIN ---

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    best_acc = 0
    
    # Load Data
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False)

    # Initialize Model
    net = ResNet18().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

    for epoch in range(200):
        train(epoch, net, trainloader, optimizer, criterion, device)
        acc = test(epoch, net, testloader, criterion, device)
        
        # Save the "Best" version of the model
        if acc > best_acc:
            print(f'Saving best model... Accuracy: {acc:.2f}%')
            torch.save(net.state_dict(), 'resnet18_cifar10.pth')
            best_acc = acc
        scheduler.step()