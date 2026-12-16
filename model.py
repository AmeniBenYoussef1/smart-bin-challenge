"""The model: which network, how images enter it, how it is saved."""
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 224
TTA = True          # average several views of each image at prediction time

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_model(name, pretrained=True):
    """Return the network `name` with 5 outputs, one per class."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
        if name == "efficientnet_b0":
            model.classifier[0].p = 0.3
    return model        # train.py decides what is frozen


def tta_views(batch):
    """The batch, its mirror, and a slightly zoomed version of both."""
    if not TTA:
        return [batch]
    m = IMAGE_SIZE // 16
    zoom = nn.functional.interpolate(batch[:, :, m:-m, m:-m], size=IMAGE_SIZE,
                                     mode="bilinear", align_corners=False)
    return [batch, batch.flip(-1), zoom, zoom.flip(-1)]


@torch.no_grad()
def predict(model, images):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()
    device = next(model.parameters()).device
    batch = torch.stack([eval_transform(im.convert("RGB")) for im in images]).to(device)
    views = tta_views(batch)
    return (sum(model(v).softmax(dim=1) for v in views) / len(views)).cpu()


class Ensemble(nn.Module):
    """Average the probabilities of several models."""
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        p = sum(m(x).softmax(dim=1) for m in self.models) / len(self.models)
        return p.clamp_min(1e-8).log()      # so that softmax gives back the average


def save_model(model, name, path="model.pt"):
    """model: one network or a list of networks."""
    if isinstance(model, list):     # half precision keeps the file small enough for GitHub
        weights = [{k: v.half().cpu() if v.is_floating_point() else v.cpu()
                    for k, v in m.state_dict().items()} for m in model]
    else:
        weights = model.state_dict()
    torch.save({"name": name, "weights": weights}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    weights = saved["weights"]
    models = []
    for w in weights if isinstance(weights, list) else [weights]:
        model = build_model(saved["name"], pretrained=False)
        model.load_state_dict(w)
        models.append(model)
    return (models[0] if len(models) == 1 else Ensemble(models)).eval()