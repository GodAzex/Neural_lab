from neuron import neuron,train_data_XOR
from layer import layer

class network:
    def __init__(self,layers):
        self.layers = layers
        
        
        for i in range(len(self.layers)-1):
            if len(self.layers[i].neurons) != self.layers[i+1].weight_count:
                raise ValueError("Layer values are not correct")
            

            
    def forward(self,inputs):
        layer_input = inputs
        layer_outputs  = [inputs]

        for l in self.layers:
            layer_input = l.predict(layer_input)
            layer_outputs.append(layer_input)
        return layer_outputs

    def predict(self,inputs):
        return self.forward(inputs)[-1]

    
        


    

            
            
            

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

network0 = network([
    layer(4,2),
    layer(6,4),
    layer(1,6)
    
])

print(network0.predict([1,0]))