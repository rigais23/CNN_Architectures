import os
import shutil

DATA_PATH= os.path.join("..", "data")

TRAIN_FOLDER = os.path.join(DATA_PATH, "train")
TEST_FOLDER = os.path.join(DATA_PATH, "test")


os.makedirs(TRAIN_FOLDER, exist_ok=True)
os.makedirs(os.path.join(TRAIN_FOLDER, "images"), exist_ok=True)
os.makedirs(os.path.join(TRAIN_FOLDER, "annotations"), exist_ok=True)

os.makedirs(TEST_FOLDER, exist_ok=True)
os.makedirs(os.path.join(TEST_FOLDER, "images"), exist_ok=True)
os.makedirs(os.path.join(TEST_FOLDER, "annotations"), exist_ok=True)



def create_folder(folder: str, folder_path : str, annotations_path: str, images_path:str):
    annotations_path_og = os.path.join(DATA_PATH, "Annotations")
    images_path_og = os.path.join(DATA_PATH, "JPEGImages")

    with open(os.path.join(DATA_PATH, f"{folder.lower()}.txt")) as f:
        lines = f.readlines()

    for line in lines:
        print(line)
        image_name = f"{line[:-1]}.jpg"
        annotation_name = f"{line[:-1]}.xml"
        try:    
            shutil.move(
                os.path.join(images_path_og, image_name),
                os.path.join(images_path, image_name),
            )
            shutil.move(
                os.path.join(annotations_path_og, annotation_name),
                os.path.join(annotations_path, annotation_name),
            )
        except Exception as e:
            print(f"Error {e} occured with file {line}")
    

if __name__=="__main__":
    create_folder("train", TRAIN_FOLDER, os.path.join(TRAIN_FOLDER, "annotations"),os.path.join(TRAIN_FOLDER, "images"))
    create_folder("test", TEST_FOLDER, os.path.join(TEST_FOLDER, "annotations"),os.path.join(TEST_FOLDER, "images"))

