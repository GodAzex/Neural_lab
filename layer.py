from neuron import neuron

class layer:

    def __init__(self,neuron_count,weight_count):
        self.neurons = []
        self.weight_count = weight_count
        for i in range(neuron_count):
            self.neurons.append(neuron(weight_count))


    def predict(self,inputs):
        if len(inputs) != self.weight_count:
            raise ValueError("Input and Weights are not same count!")

        layer_outputs = []
        for n in self.neurons:
            layer_outputs.append(n.predict(inputs))
        return layer_outputs

    def update(self,inputs,deltas,lr):
        for i in range(len(self.neurons)):
            for w in self.neurons[i].weights:
                self.neurons[i].weights[w]+=lr*deltas[i]*inputs[w]
            self.neurons[i].bias+= lr*deltas[i]      

    
        

