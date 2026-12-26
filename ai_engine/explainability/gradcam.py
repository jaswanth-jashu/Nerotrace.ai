
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import cv2

from PIL import Image
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.models.mri_classifier import create_model


CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

CHECKPOINT_PATH = (
    BASE_DIR / "reports" /
    "checkpoints" / "best_mri_classifier.pth"
)

OUTPUT_DIR = BASE_DIR / "reports" / "gradcam"


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_hook = target_layer.register_forward_hook(
            self.save_activation
        )

        self.backward_hook = target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(self, module, inputs, output):

        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):

        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):

        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)

        predicted_class = output.argmax(dim=1).item()

        if target_class is None:
            target_class = predicted_class

        score = output[:, target_class]

        score.backward()

        gradients = self.gradients
        activations = self.activations

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * activations).sum(dim=1)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return predicted_class, output.detach(), cam

    def close(self):

        self.forward_hook.remove()
        self.backward_hook.remove()


def load_model():

    device = torch.device("cpu")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model = create_model(
        num_classes=4,
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model


def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    original_image = image.resize((224, 224))

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    input_tensor = transform(image).unsqueeze(0)

    return original_image, input_tensor


def generate_gradcam(image_path):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model = load_model()

    original_image, input_tensor = preprocess_image(image_path)

    target_layer = model.layer4[-1]

    gradcam = GradCAM(model, target_layer)

    try:
        predicted_class, logits, heatmap = gradcam.generate(
            input_tensor
        )
    finally:
        gradcam.close()

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    confidence = probabilities[predicted_class].item()

    original_array = np.array(original_image)

    heatmap_uint8 = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_array,
        0.55,
        colored_heatmap,
        0.45,
        0
    )

    output_path = OUTPUT_DIR / (
        Path(image_path).stem + "_gradcam.jpg"
    )

    Image.fromarray(overlay).save(output_path)

    print("\n===== NEUROTRACE GRAD-CAM RESULTS =====")
    print("Predicted class:", CLASS_NAMES[predicted_class])
    print(f"Model confidence: {confidence * 100:.2f}%")
    print("Grad-CAM image saved:", output_path)

    print("\nAll class probabilities:")

    for index, class_name in enumerate(CLASS_NAMES):
        print(
            f"{class_name}: "
            f"{probabilities[index].item() * 100:.2f}%"
        )

    print(
        "\nResearch prototype only. "
        "This output is not a medical diagnosis."
    )

    return output_path


if __name__ == "__main__":

    sample_image = (
        BASE_DIR / "Training" /
        "glioma" / "Tr-glTr_0000.jpg"
    )

    if not sample_image.exists():
        raise FileNotFoundError(
            f"Sample MRI image not found: {sample_image}"
        )

    generate_gradcam(sample_image)
