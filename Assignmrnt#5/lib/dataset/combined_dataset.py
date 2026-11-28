from torch.utils.data import Dataset


class CombinedDataset(Dataset):
    """A training-only view over detection datasets with identical classes."""

    def __init__(self, name, datasets):
        if not datasets:
            raise ValueError('At least one dataset is required')
        classes = datasets[0].classes
        for dataset in datasets[1:]:
            if dataset.classes != classes:
                raise ValueError('Cannot combine datasets with different classes')

        self._name = name
        self._classes = classes
        self._image_data = []
        self._image_index = []
        for dataset in datasets:
            if dataset.image_data is not None:
                self._image_data.extend(dataset.image_data)
                self._image_index.extend(dataset.image_index)

    def __getitem__(self, index):
        return self._image_data[index]

    def __len__(self):
        return len(self._image_data)

    @property
    def name(self):
        return self._name

    @property
    def classes(self):
        return self._classes

    @property
    def num_classes(self):
        return len(self._classes)

    @property
    def image_data(self):
        return self._image_data

    @property
    def image_index(self):
        return self._image_index
