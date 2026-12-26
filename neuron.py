import math
import random
class neuron():

    def __init__(self,weight_number):
        weight_list = []
        for i in range(weight_number):
            weight_list.append(random.uniform(-1,1))
        self.weights = weight_list
        self.bias = random.uniform(-1,1)


    def predict(self,inputs):

        if len(inputs) != len(self.weights):
            raise ValueError("Input and Weight count are not same")
        
        z = 0
        for i in range(len(inputs)):
            z += inputs[i]*self.weights[i]
        z+= self.bias
        result = 1 / (1 + math.exp(-z))
        return result

    
    def train(self,train_data,lr):
        for inputs,expected in train_data:
            result = self.predict(inputs=inputs)
            if not result == expected:
                error = expected - result
                for i in range(len(self.weights)):
                    self.weights[i] =  self.weights[i]+lr*error*inputs[i]
                self.bias = self.bias+lr*error


    def stats(self):
        for i in self.weights:
            print(f"Weight = {i}")
        print(f"Bias = {self.bias}")

    def accuracy(self,train_data):
        total_number = 0
        true_number = 0
        for inputs,expected in train_data:
            result = self.predict(inputs=inputs)
            if result <= 0.5:
                result = 0
            else:
                result = 1
            if result == expected:
                total_number += 1
                true_number += 1
            else:
                total_number+=1
        accuracy_calc = true_number/total_number*100
        return accuracy_calc
    

max_epoch = 300
lr = 0.1
train_data_AND = [
    ((0,0),0),
    ((0,1),0),
    ((1,0),0),
    ((1,1),1),
]
train_data_OR = [
    ((0,0),0),
    ((1,0),1),
    ((0,1),1),
    ((1,1),1),
]
train_data_XOR = [
    ((0,0),0),
    ((0,1),1),
    ((1,0),1),
    ((1,1),0),
]







