import cv2
import torch
from torchvision import transforms
from PIL import Image
from model import UWCNN  # Your model class file

# Load model once
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UWCNN()
model.load_state_dict(torch.load("model/uwcnn_weights.pth", map_location=device))
model.to(device)
model.eval()

def restore_image(input_path, output_path):
    # Load image
    img = Image.open(input_path).convert('RGB')
    transform = transforms.ToTensor()
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Run model
    with torch.no_grad():
        restored = model(img_tensor)
        restored = torch.clamp(restored, 0, 1)

    # Convert to OpenCV image
    restored_img = restored.squeeze(0).permute(1,2,0).cpu().numpy()
    restored_img = (restored_img * 255).astype('uint8')
    restored_img = cv2.cvtColor(restored_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, restored_img)
    return output_path
