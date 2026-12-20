class neuron():

    def __init__(self,weight1,weight2,bias):
        self.weight1 = weight1
        self.weight2 = weight2
        self.bias = bias


    def predict(self,input1,input2):
        z = input1*self.weight1+input2*self.weight2+self.bias
        if z <= 0:
            z = 0
        else:
            z = 1
        return z

    
    def train(self,train_data,lr):
        for inputs,expected in train_data:
            result = self.predict(input1=inputs[0],input2=inputs[1])
            if not result == expected:
                error = expected-result
                self.weight1 = self.weight1+lr*error*inputs[0]
                self.weight2 = self.weight2+lr*error*inputs[1]
                self.bias = self.bias+lr*error


    def stats(self):
        print(f"Stats: w1 = {self.weight1}, w2 = {self.weight2}, bias = {self.bias}")

    def accuracy(self,train_data):
        total_number = 0
        true_number = 0
        for inputs,expected in train_data:
            result = self.predict(input1=inputs[0],input2=inputs[1])
            if result == expected:
                total_number += 1
                true_number += 1
            else:
                total_number+=1
        accuracy_calc = true_number/total_number*100
        return accuracy_calc
    

max_epoch = 300
lr = 0.1
train_data = [
    ((0,0),0),
    ((0,1),0),
    ((1,0),0),
    ((1,1),1),
]


neuron1 = neuron(0,1,0)



for i in range(max_epoch):

    neuron1.train(train_data=train_data,lr=lr)
    acc = neuron1.accuracy(train_data=train_data)

    print(f"Epoch = {i+1}, Accuracy = {acc}")
    if acc == 100:
        break
