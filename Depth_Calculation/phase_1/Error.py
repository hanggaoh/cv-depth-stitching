
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
plt.style.use('seaborn-whitegrid')

class Error:
    def __init__(self) -> None:
        self.actual_Telda_Pair = None
    
    def addData(self, dataPair):
        self.actual_Telda_Pair = dataPair
        self.__calculate_Error()
    
    def __calculate_Error(self):
        self.errors = [np.linalg.norm(np.subtract(p[0], p[1])) for p in self.actual_Telda_Pair]
        self.distance = [np.linalg.norm(p[0]) for p in self.actual_Telda_Pair]
        self.mean = np.mean(self.errors)
        self.std = np.std(self.errors)

    def visual_Error_In_Imamge(self, path_Image = None, path_Save = None):
        plt.plot(self.actual_Telda_Pair[:, 0, 0], self.actual_Telda_Pair[:, 0, 1], "o", color = "blue")
        plt.plot(self.actual_Telda_Pair[:, 1, 0], self.actual_Telda_Pair[:, 1, 1], "o", color = "red")
        if path_Image:
            img = mpimg.imread(path_Image)
            plt.imshow(img)
        plt.legend(labels=['actual', 'estimated'], loc='best')
        plt.title(f'mean: {round(self.mean, 2)}, std: {round(self.std, 2)}')
        plt.show()
        if path_Save:
            plt.savefig(path_Save)

    def visual_Error_In_Cube():
        pass