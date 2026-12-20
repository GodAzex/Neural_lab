from neuron import neuron,train_data_XOR

class network:
    def __init__(self):
        self.neuron1 = neuron([0.2,0.5],-1)
        self.neuron2 = neuron([1,0.1],1)
        self.neuron3 = neuron([0.2,0.8],-0.5)

    def predict(self,inputs):
        output1 = self.neuron1.predict(inputs)
        output2 = self.neuron2.predict(inputs)

        output3 = self.neuron3.predict([output1,output2])
        return output3

    def train(self,train_data,lr):
        for inputs,expected in train_data:
            output1 = self.neuron1.predict(inputs)
            output2 = self.neuron2.predict(inputs)

            output3 = self.neuron3.predict([output1,output2])
            error = expected - output3
            outputs = [output1,output2]
            if not error == 0:
                for i in range(len(self.neuron3.weights)):
                    self.neuron3.weights[i] = self.neuron3.weights[i]+lr*error*outputs[i]
                self.neuron3.bias = self.neuron3.bias+lr*error
            print(error)

network0 = network()

network0.train(train_data_XOR,0.1)
print("---")
network0.train(train_data_XOR,0.1)
print("---")
network0.train(train_data_XOR,0.1)