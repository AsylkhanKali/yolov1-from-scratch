import sys

import torch 
from PIL import Image
from torchvision import transforms

from model import Yolov1
from utils import cellboxes_to_boxes, non_max_suppression, plot_image

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = Yolov1(split_size = 7, num_boxes = 2, num_classes = 20)

checkpoint = torch.load(
    "final_checkpoint.pth.tar",
    map_location = 'cpu',
    weights_only=True,
)

model.load_state_dict(checkpoint["state_dict"])
del checkpoint

model.to(device).eval()

with Image.open(sys.argv[1]) as source:
    image = source.convert('RGB')

transform = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
])

x = transform(image).unsqueeze(0).to(device)

with torch.inference_mode():
    predictions = model(x)
    
boxes = non_max_suppression(
    cellboxes_to_boxes(predictions)[0],
    iou_threshold=0.5,
    threshold=0.4,
    box_format='midpoint',
)

print(f'Detected {len(boxes)} objects')
plot_image(image, boxes)