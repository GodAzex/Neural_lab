from neuron import neuron,train_data_XOR


class network:
    def __init__(self,weight_number,hidden_layer_neuron_number):
        
        self.neuron3 = neuron(hidden_layer_neuron_number)
        self.hidden_neurons = []
        for i in range(hidden_layer_neuron_number):
            self.hidden_neurons.append(neuron(weight_number))
            
    def predict(self,inputs):
        hidden_neuron_inputs = []
        for i in range(len(self.hidden_neurons)):
            hidden_neuron_inputs.append(self.hidden_neurons[i].predict(inputs))
        
        output = self.neuron3.predict(hidden_neuron_inputs)
        return output

    def train(self,train_data,lr):
        for inputs,expected in train_data:
            hidden_neuron_inputs = []
            for i in self.hidden_neurons:
                hidden_neuron_inputs.append(i.predict(inputs))


            output3 = self.neuron3.predict(hidden_neuron_inputs)
            error = expected - output3

            hidden_errors = []
            for i in range(len(hidden_neuron_inputs)):
                hidden_errors.append(error*self.neuron3.weights[i])

            hidden_deltas = []
            for i in range(len(hidden_errors)):
                hidden_deltas.append(hidden_errors[i]*(hidden_neuron_inputs[i]*(1-hidden_neuron_inputs[i])))

            if output3 != expected:
                for i in range(len(self.neuron3.weights)):
                    self.neuron3.weights[i] += lr*error*hidden_neuron_inputs[i]
                self.neuron3.bias += lr*error

                for i in range(len(self.hidden_neurons)):
                    delta = hidden_deltas[i]
                    for j in range(len(self.hidden_neurons[i].weights)):
                        self.hidden_neurons[i].weights[j] += lr*delta*inputs[j]
                    self.hidden_neurons[i].bias += lr * delta

            
            
            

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

input1 = int(input("How much hidden layer neuron: "))
input2 = int(input("How much weight: "))
               
network0 = network(weight_number=input2,hidden_layer_neuron_number=input1)

for i in range(50000):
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
