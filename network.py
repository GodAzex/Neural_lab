from neuron import neuron,train_data_XOR


class network:
    def __init__(self,weight_number):
        
        self.neuron1 = neuron(weight_number)
        self.neuron2 = neuron(weight_number)
        self.neuron3 = neuron(2)

    def predict(self,inputs):

        if len(inputs) != len(self.weights):
            raise ValueError("Input and weight counts are not same!")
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
            error1 = error*self.neuron3.weights[0]
            error2 = error*self.neuron3.weights[1]
            delta1 = error1 * (output1 * (1-output1))
            delta2 = error2 * (output2*(1-output2))
            outputs = [output1,output2]
            if not error == 0:
                for i in range(len(self.neuron3.weights)):
                    self.neuron3.weights[i] = self.neuron3.weights[i]+lr*error*outputs[i]
                self.neuron3.bias = self.neuron3.bias+lr*error
                for i in range(len(self.neuron1.weights)):
                    self.neuron1.weights[i] = self.neuron1.weights[i]+lr*delta1*inputs[i]
                self.neuron1.bias = self.neuron1.bias+lr*delta1
                for i in range(len(self.neuron2.weights)):
                    self.neuron2.weights[i] = self.neuron2.weights[i]+lr*delta2*inputs[i]
                self.neuron2.bias = self.neuron2.bias+lr*delta2

    def accuracy(self,train_data):
        total_numbers = 0
        true_number = 0
        for inputs,expected in train_data:
            output3 = self.predict(inputs)

            if output3 <= 0.5:
                output3 = 0
            else:
                output3 = 1
            if output3 == expected:
                total_numbers +=1
                true_number+=1
            else:
                total_numbers+=1
        acc = true_number/total_numbers*100
        return acc

    def error_calculator(self,train_data):
        total_error = 0
        total_number = 0
        for inputs,expected in train_data:
            result = self.predict(inputs=inputs)
            error = abs(expected - result)
            total_error += error
            total_number+=1
        total_error_calculated = total_error/total_number
        return total_error_calculated    

network0 = network(2)

for i in range(10000):
    network0.train(train_data=train_data_XOR,lr=0.1)
    acc = network0.accuracy(train_data=train_data_XOR)
    error = network0.error_calculator(train_data=train_data_XOR)
    print(f"Epoch = {i+1} Acc = {acc} Error = {error}")
    if acc == 100 and error < 0.05:
        break

print("done traning")

print(network0.predict([0,0]))
print(network0.predict([0,1]))
print(network0.predict([1,0]))
print(network0.predict([1,1]))
