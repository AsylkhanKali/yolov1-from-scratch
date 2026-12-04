from train import *
model = Yolov1(split_size = 7, num_boxes = 2, num_classes = 20).to(DEVICE)
model.load_state_dict(torch.load("final_checkpoint.pth.tar",
                                 map_location="cpu", weights_only = True)["state_dict"])
for split in ("train_split", "val"):
    p, t = get_bboxes(DataLoader(VOCDataset(f"data/{split}.csv", IMG_DIR, LABEL_DIR, transform=transform), batch_size=BATCH_SIZE), model, 0.5, 0.05, device = DEVICE)
    print(split, float(mean_average_precision(p, t)))