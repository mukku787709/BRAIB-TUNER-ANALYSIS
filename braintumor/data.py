import tensorflow as tf

IMG_SIZE = (224, 224)


def load_splits(data_dir, batch_size=32, seed=42, val_frac=0.15, test_frac=0.15):
    """Load class folders (data_dir/<class_name>/*.jpg) and split into train/val/test.

    Returns (train_ds, val_ds, test_ds, class_names). The split is made once with a
    fixed seed, so the test set never leaks into training.
    """
    full = tf.keras.utils.image_dataset_from_directory(
        data_dir, image_size=IMG_SIZE, batch_size=None, shuffle=True, seed=seed, label_mode="int"
    )
    class_names = full.class_names
    n = int(full.cardinality().numpy())
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    if n_test < 1 or n_val < 1:
        raise ValueError(f"Only {n} images found in '{data_dir}'. Need more data to make train/val/test splits.")

    test = full.take(n_test)
    val = full.skip(n_test).take(n_val)
    train = full.skip(n_test + n_val)

    def prep(ds, shuffle=False):
        if shuffle:
            ds = ds.shuffle(1000, seed=seed)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return prep(train, shuffle=True), prep(val), prep(test), class_names
