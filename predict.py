import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from PIL import Image
from tkinter import Tk, filedialog

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Load dataset classes
data_dir = "data_split/train"  # same dataset folder as training
train_dataset = datasets.ImageFolder(data_dir)
class_names = train_dataset.classes
print(f"Classes: {class_names}")

# Load model
print("Loading model...")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, len(class_names))
model.load_state_dict(torch.load("crop_disease_resnet18.pth", map_location=device))
model = model.to(device)
model.eval()
print("Model loaded successfully.")

# Prediction function
def predict_image(image_path):
    print(f"Predicting image: {image_path}")
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        _, preds = torch.max(outputs, 1)

    print(f"Prediction index: {preds.item()}")
    return class_names[preds.item()]

# Main program
if __name__ == "__main__":
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    file_path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )
    root.destroy()  

    if not file_path:
        print("No file selected.")
    else:
        prediction = predict_image(file_path)
        print(f"Predicted Class: {prediction}")
