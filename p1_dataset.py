from torch.utils.data import DataLoader, Dataset


class ImageDataset(Dataset):
    def __init__(self, file_path, csv_path, transform=None):
        self.csv_path = csv_path
        self.path = file_path
        self.transform = transform
        if transform:
            self.transform = transform
        else:
            self.transform = trns.Compose(
                [
                    trns.Resize([32, 28]),
                    trns.ToTensor(),
                    trns.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )

        self.imgname_csv = []
        self.labels_csv = []
        self.files = []
        self.labels = []
        with open(self.csv_path, "r", newline="") as file:
            reader = csv.reader(file, delimiter=",")
            next(reader)
            for row in reader:
                img_name, label = row
                self.imgname_csv.append(img_name)
                self.labels_csv.append(torch.tensor(int(label)))

        for x in os.listdir(self.path):
            if x.endswith(".png") and x in self.imgname_csv:
                self.files.append(os.path.join(self.path, x))
                self.labels.append(self.labels_csv[self.imgname_csv.index(x)])

    def __getitem__(self, idx):
        data = Image.open(self.files[idx])
        data = self.transform(data)
        return data, self.labels[idx]

    def __len__(self):
        return len(self.files)