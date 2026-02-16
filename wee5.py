pip install torch torchvision transformers numpy matplotlib pillow
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    VisionEncoderDecoderModel,
    ViTImageProcessor,
    AutoTokenizer
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================================================
# STAGE 1 & 2: (Setup + Libraries handled externally)
# ======================================================

# ======================================================
# STAGE 3: Image Captioning using BLIP
# ======================================================

def image_captioning_blip(image_path):
    print("\nRunning BLIP Image Captioning...")

    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(device)

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)

    caption_ids = model.generate(**inputs)
    caption = processor.decode(caption_ids[0], skip_special_tokens=True)

    print("Generated Caption (BLIP):", caption)
    return caption


# ======================================================
# STAGE 4: Attention-Based Image Captioning
# ======================================================

def attention_captioning(image_path):
    print("\nRunning Attention-Based Captioning...")

    model = VisionEncoderDecoderModel.from_pretrained(
        "nlpconnect/vit-gpt2-image-captioning"
    ).to(device)

    processor = ViTImageProcessor.from_pretrained(
        "nlpconnect/vit-gpt2-image-captioning"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        "nlpconnect/vit-gpt2-image-captioning"
    )

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)

    caption_ids = model.generate(**inputs)
    caption = tokenizer.decode(caption_ids[0], skip_special_tokens=True)

    print("Generated Caption (Attention Model):", caption)
    return caption


# ======================================================
# STAGE 5: Saliency Map using ResNet
# ======================================================

def generate_saliency_map(image_path):
    print("\nGenerating Saliency Map...")

    model = models.resnet18(pretrained=True).to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).to(device)
    image_tensor.requires_grad_()

    output = model(image_tensor.unsqueeze(0))
    class_idx = torch.argmax(output)

    model.zero_grad()
    output[0, class_idx].backward()

    saliency = image_tensor.grad.abs().cpu().squeeze()
    saliency, _ = torch.max(saliency, dim=0)

    plt.figure()
    plt.imshow(saliency.numpy(), cmap="hot")
    plt.title("Saliency Map")
    plt.axis("off")
    plt.show()


# ======================================================
# STAGE 6: Neural Style Transfer
# ======================================================

def load_image(image_path, size=256):
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor()
    ])
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)
    return image.to(device)


def content_loss(target, content):
    return torch.mean((target - content) ** 2)


def gram_matrix(feature_map):
    _, C, H, W = feature_map.size()
    features = feature_map.view(C, H * W)
    return torch.mm(features, features.t()) / (C * H * W)


def style_loss(target, style):
    return torch.mean((gram_matrix(target) - gram_matrix(style)) ** 2)


def neural_style_transfer(content_path, style_path, steps=300):
    print("\nRunning Neural Style Transfer...")

    vgg = models.vgg19(pretrained=True).features.to(device).eval()

    content_image = load_image(content_path)
    style_image = load_image(style_path)

    target = content_image.clone().requires_grad_(True)

    optimizer = optim.Adam([target], lr=0.01)

    for step in range(steps):
        optimizer.zero_grad()

        target_features = vgg(target)
        content_features = vgg(content_image)
        style_features = vgg(style_image)

        c_loss = content_loss(target_features, content_features)
        s_loss = style_loss(target_features, style_features)

        loss = c_loss + 1e6 * s_loss
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            print(f"Step {step}, Loss: {loss.item()}")

    output = target.detach().cpu().squeeze().permute(1, 2, 0).numpy()

    plt.figure()
    plt.imshow(output)
    plt.title("Stylized Image")
    plt.axis("off")
    plt.show()


# ======================================================
# MAIN EXECUTION
# ======================================================

if __name__ == "__main__":
    image_path = "sample.jpg"        # Replace with your test image
    content_path = "content.jpg"     # Replace for style transfer
    style_path = "style.jpg"         # Replace for style transfer

    # Stage 3
    image_captioning_blip(image_path)

    # Stage 4
    attention_captioning(image_path)

    # Stage 5
    generate_saliency_map(image_path)

    # Stage 6
    neural_style_transfer(content_path, style_path)
