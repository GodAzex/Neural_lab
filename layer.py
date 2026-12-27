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
        for neuron in self.neurons:
            layer_outputs.append(neuron.predict(inputs))
        return layer_outputs

       
layer1 = layer(10,20)
layer2 = layer(5,10)
layer3 = layer(1,5)

layer1_output = layer1.predict([1,0,1,2,3,1,1,0,1,2,-2,-5,1,2,3,1,0,1,2,7])
layer2_output = layer2.predict(layer1_output)
layer3_output = layer3.predict(layer2_output)
print(f"Layer1 Output = {layer1_output} \n Layer2 Output = {layer2_output}\n Layer3 Output = {layer3_output}")