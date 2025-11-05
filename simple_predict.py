import sys
from predict import predict_disease

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python simple_predict.py <image_path>")
        print("Example: python simple_predict.py test_images/leaf.jpg")
    else:
        image_path = sys.argv[1]
        predict_disease(image_path)
