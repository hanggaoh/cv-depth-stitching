from material.Tsai_Calibration import get_coordinates_to_csv
from get_k1 import get_k1
from get_matrix_HRtoL_and_baseline import get_matrix_HRtoL_and_baseline

get_coordinates_to_csv('./material/W3_L.jpg', './material/W3_Coords_L.csv', 'W3_L')
get_coordinates_to_csv('./material/W3_R.jpg', './material/W3_Coords_R.csv', 'W3_R')
get_coordinates_to_csv('./material/GoPro_L.JPG', './material/GoPro_Coords_L.csv', 'GoPro_L')
get_coordinates_to_csv('./material/GoPro_R.JPG', './material/GoPro_Coords_R.csv', 'GoPro_R')

get_k1('./material/W3_L.jpg', './tsai_coordinate_output_W3_L.csv', 'W3_L')
get_k1('./material/W3_R.jpg', './tsai_coordinate_output_W3_R.csv', 'W3_R')
get_k1('./material/GoPro_L.jpg', './tsai_coordinate_output_GoPro_L.csv', 'GoPro_L')
get_k1('./material/GoPro_R.jpg', './tsai_coordinate_output_GoPro_R.csv', 'GoPro_R')

get_matrix_HRtoL_and_baseline('./material/W3_L.jpg', './material/W3_Coords_L.csv', './material/W3_R.jpg',
                              './material/W3_Coords_R.csv', 'W3')
get_matrix_HRtoL_and_baseline('./material/GoPro_L.JPG', './material/GoPro_Coords_L.csv', './material/GoPro_R.jpg',
                              './material/GoPro_Coords_R.csv', 'GoPro')
