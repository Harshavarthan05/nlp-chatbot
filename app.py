import streamlit as st
import torch
from chat import NeuralNetwork
from chat import bag_of_words, tokenize
from chat import intents
import json
import random
import os

@st.cache_resource
def load_model():
    data = torch.load("chatbot_model.pth")

    input_size = data["input_size"]
    hidden_size = data["hidden_size"]
    output_size = data["output_size"]
    all_words =data["all_words"]
    tags = data["tags"]
    model_state = data["model_state"]

    model = NeuralNetwork(input_size, hidden_size, output_size)
    model.load_state_dict(model_state)
    model.eval()

    return model, all_words, tags

model, all_words, tags = load_model()

with open("intents.json", "r") as f:
    intents = json.load(f)

def get_response(sentence):
    sentence = tokenize(sentence)
    X = bag_of_words(sentence, all_words)
    X = X.reshape(1, X.shape[0])
    X = torch.from_numpy(X)

    output = model(X)
    _, predicted = torch.max(output, dim = 1)

    tag = tags[predicted.item()]
    probs = torch.softmax(output,dim=1)
    prob = probs[0][predicted.item()]

    if prob.item() > 0.3:
        for intent in intents["intents"]:
            if tag == intent["tag"]:
                return random.choice(intent["response"])
    else:
        return "I do not understand...."

st.title("🌎 Countries Explore Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    st.chat_message(message["role"]).write(message["content"])

prompt = st.chat_input("Ask something...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    if prompt.lower() in ["quit", "exit", "goodbye", "thankyou", "bye"]:
        response = "Goodbye 👋🏼"
    else:
        response = get_response(prompt)

    st.session_state.messages.append({"role": "assistant", "content": response})

    st.chat_message("assistant").write(response)