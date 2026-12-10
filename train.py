from pathlib import Path
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "split"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
IMG_SIZE = (224, 224)
BATCH = 16
SEED = 42

def main():
    train_dir, val_dir, test_dir = [DATA / x for x in ("train", "val", "test")]
    if not all(p.exists() for p in (train_dir, val_dir, test_dir)):
        raise SystemExit("Run first: python src/prepare_dataset.py")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=IMG_SIZE, batch_size=BATCH, label_mode="int",
        shuffle=True, seed=SEED)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, image_size=IMG_SIZE, batch_size=BATCH, label_mode="int",
        shuffle=False)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=IMG_SIZE, batch_size=BATCH, label_mode="int",
        shuffle=False)
    class_names = train_ds.class_names
    if len(class_names) < 2:
        raise SystemExit("Need at least two fracture class folders.")
    if val_ds.class_names != class_names or test_ds.class_names != class_names:
        raise SystemExit("Train/validation/test class folders do not match.")
    (MODEL_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2))
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)
    test_ds = test_ds.cache().prefetch(autotune)

    augment = tf.keras.Sequential([
        layers.RandomRotation(0.04),
        layers.RandomZoom(0.08),
        layers.RandomContrast(0.1)
    ], name="augmentation")

    # Transfer learning with ImageNet-pretrained MobileNetV2.
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = augment(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(class_names), activation="softmax")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODEL_DIR / "bone_fracture_model.keras",
                                           monitor="val_loss", save_best_only=True)
    ]
    print("\nTraining classifier head...")
    model.fit(train_ds, validation_data=val_ds, epochs=15, callbacks=callbacks)

    # Optional fine-tuning of the top portion of the pretrained backbone.
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print("\nFine-tuning top MobileNetV2 layers...")
    model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=callbacks)

    model = tf.keras.models.load_model(MODEL_DIR / "bone_fracture_model.keras")
    loss, accuracy = model.evaluate(test_ds, verbose=0)
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    probs = model.predict(test_ds, verbose=0)
    y_pred = probs.argmax(axis=1)
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    print(f"\nTest loss: {loss:.4f}\nTest accuracy: {accuracy:.4f}\n")
    print(report)
    (MODEL_DIR / "evaluation_report.txt").write_text(
        f"Test loss: {loss:.4f}\nTest accuracy: {accuracy:.4f}\n\n{report}\n"
        "This is an experimental dataset result, not clinical validation.\n"
    )
    print("Saved model and evaluation report in models/")

if __name__ == "__main__":
    main()
