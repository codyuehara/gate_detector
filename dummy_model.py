# save_dummy_model.py
import torch
from gate_detector import UNet5

model = UNet5()
torch.save(model.state_dict(), "dummy_model.pth")
print("Saved dummy_model.pth")
