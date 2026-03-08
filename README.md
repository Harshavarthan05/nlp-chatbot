# Countries Explore Chatbot

## Project Overview

This project is an NLP-based chatbot that can understand user message you can ask about any countries but only 32 countries can upload it like (india, USA, canada, germany, netherlands, UK, switzerland, new_zealand, france, italy, protugal, brazil, argentina, mexico, vietnam, spain, finland, japan, russia, china, malaysia, australia, scotland, UAE, south africa, egypt, denmark, austria, poland, luxemberg, iceland) only this countries are uploaded it.

The chatbot uses Natural Language Processing(NLP) technique and neural network model to classify user input and generate response

## Features

Custom training dataset using intents
Neural Network model for response prediction
Easy to run python implementation
Intractive chatbot conversation

## Technologies Used

Python
Pytorch
NLTK
Machine Learning(Scikit-learn)
Streamlit(UI)
JSON(save data)

## Project Structure

nlp_1/
|
|---app.py
|---chat.py
|---chatbot_model.pth
|---intents.json
|---README.md
|---requirements.txt

## How to run Project

step 1: train the model
run_compiler -> python chat.py

step 2: run the streamlit
run_compiler -> streamlit run app.py

## Drawbacks of the Project

In 32 Countries only 27 countries only run in the chatbot because other 5 countries it contain very high training accuracy this country won't come (germany, portugal, france, italy, netherlands)

Some country pattern are fewer pattern that i was correct it 

This chatbot accuracy is 1.0 it is Overfitting because model memorized patterns but struggle with new inputs

I can use many Intent method to specific country next i will do one intent method represent all country data details

## Prediction Level

The Prediction level of each epochs of data goes very small(0.90) to very large prediction(0.01) 

The prediction level was some what better . I use cross entropy loss method to identify prediction method

And I used Adam optimizer method it very fast to run to improve normal gradient descent

## Example Interaction

User: Hello
Bot : Hey Dude! Would you like to explore any country you want to visit I will help you

User: Tell me about USA
Bot: USA is popular for Innovation(Silicon Valley), Hollywood enteriment in Los Angeles(California), and iconic landmarks like the Statue of Liberty in Newyork, and Grand Canyon in northwestern Arizona.

## Future Improvements

Add voice Interaction
Live Maps Location(hotels, best places)
Deploy web application
Integrate with database
Add more countries

## Author

Harshavarthan B