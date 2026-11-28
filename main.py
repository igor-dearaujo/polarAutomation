from src import case_builder

listAoa = [2.0, 5.0, 7.0, 10.0]
studyFolder = case_builder.create_studyFolder_in_results(listAoa)
print(studyFolder)

case_builder.create_subfolders_in_study(listAoa, studyFolder)

case_builder.update_all_aoa(studyFolder, listAoa, 26.0)
