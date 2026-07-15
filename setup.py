from src.engine.predict import Predictor

model = Predictor()

examples = [

    "Your OTP is 452913.",

    "Congratulations! You won ₹10 lakh. Click here.",

    "Amazon package delivered.",

    "Your account has been suspended. Verify immediately.",

]

for text in examples:

    prediction, confidence = model.predict(text)

    print()

    print(text)

    print(prediction)

    print(confidence)