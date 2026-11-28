#import necessary things
import sys
import shutil
import os
import numpy as np
from PyFoam.RunDictionary.ParsedParameterFile import ParsedParameterFile
from PyFoam.Basics.DataStructures import Vector

#take the inputs of angles of attacks and create the respectiveFolders in the results subdirectory
def create_studyFolder_in_results(list_aoa: list[float]):

    folder_name:str = "sweep_"

    for aoa in list_aoa:
        folder_name = folder_name + f"_{aoa}"

    target = os.path.join('results', folder_name)
    os.makedirs(target, exist_ok=True)

    return target


    
def create_subfolders_in_study(list_aoa: list[float], studyFolder):

    for aoa in list_aoa:
        shutil.copytree('baseCase', os.path.join(studyFolder, f"{aoa}"), dirs_exist_ok=True)



def update_aoa_in_case(case_dir:dir, aoa:float, Umag:float):

    Ux = Umag * np.cos(aoa * np.pi / 180)
    Uy = Umag * np.sin(aoa * np.pi / 180)

    Lx = np.sin(aoa * np.pi / 180)
    Ly = np.cos(aoa * np.pi / 180)

    Dx = np.cos(aoa * np.pi / 180)
    Dy = - np.sin(aoa * np.pi / 180)

    controlDict = ParsedParameterFile(case_dir + "/system/controlDict")
    controlDict["functions"]["forceCoeffs1"]["liftDir"] = Vector(Lx, Ly, 0)
    controlDict["functions"]["forceCoeffs1"]["dragDir"] = Vector(Dx, Dy, 0)
    controlDict.writeFile()

    UinitialDict = ParsedParameterFile(case_dir + "/0/U")
    UinitialDict["internalField"] = ["uniform", Vector(Ux, Uy, 0)]
    UinitialDict.writeFile()


def update_all_aoa(studyFolder: dir, list_aoa: list[float], Umag:float):

    for aoa in list_aoa:
        case_path = os.path.join(studyFolder, f'{aoa}')
        update_aoa_in_case(case_path, aoa, Umag)


#for each angle of attack create a copy of the baseCase files
#based on the angle of attack update the velocity decomposition and also the controlDict vector
