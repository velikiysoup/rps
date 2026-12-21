from torch import nn
from torchvision.models import shufflenet_v2_x0_5

from rps.models.simple_cnn import SimpleCnn

def build_model(name='Simple', pretrained=False, num_classes=3):
    if name == 'Simple':
        return SimpleCnn(num_classes)

    weights = 'DEFAULT' if pretrained else None
    if name == 'ShuffleNet':
        model =  shufflenet_v2_x0_5(weights=weights)
        model.fc = nn.Linear(1024, num_classes, bias=True)
    else:
        raise ValueError(f'No such model: {name}')

    return model
