"""
train.py – Fine-tune / retrain the tomato disease classifier.

Usage:
    python train.py

Expected dataset layout:
    dataset/
        Bacterial_Spot/   *.jpg ...
        Early_Blight/     *.jpg ...
        Late_Blight/      *.jpg ...
        Leaf_Mold/        ...
        Septoria_Leaf_Spot/
        Spider_Mites/
        Target_Spot/
        Tomato_Mosaic_Virus/
        Tomato_Yellow_Leaf_Curl_Virus/
        Healthy/

The trained model is saved to:  tomato_best_model/best_tomato_model.keras
A class_names.txt is written alongside it so model_utils.py picks up the
correct labels automatically.
"""

from pathlib import Path

import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "tomato_best_model"
MODEL_PATH = MODEL_DIR / "best_tomato_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.txt"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15


def build_model(num_classes: int) -> tf.keras.Model:
    base = tf.keras.applications.ResNet50V2(
        input_shape=IMAGE_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    x = tf.keras.layers.RandomFlip("horizontal_and_vertical")(x)
    x = tf.keras.layers.RandomRotation(0.12)(x)
    x = tf.keras.layers.RandomZoom(0.1)(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_DIR}. "
            "Create sub-folders per disease class and put leaf images inside."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )

    class_names = train_ds.class_names
    print("Classes:", class_names)

    # Save class names so the inference code picks them up
    CLASS_NAMES_PATH.write_text("\n".join(class_names))

    model = build_model(num_classes=len(class_names))

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH),
            save_best_only=True,
            monitor="val_accuracy",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.4,
            patience=2,
            verbose=1,
        ),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

    model.save(MODEL_PATH)
    print(f"\n✅ Model saved → {MODEL_PATH}")
    print(f"✅ Class names saved → {CLASS_NAMES_PATH}")


if __name__ == "__main__":
    main()
