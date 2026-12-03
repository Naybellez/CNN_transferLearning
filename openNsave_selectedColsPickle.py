from OpenSelectedPicklesFuncs import oneBIGdf

local_path = '../.././'
pickle_path = local_path+"P4_saves/higherLR/results_pkls/selected_cols/"

# load data from mutliple modles into one large dataframe
all_df = oneBIGdf(pickle_path, ['3c2l','6c3l']) #['2c2l','3c2l','4c3l','6c3l','7c3l','8c3l']

all_df.to_pickle(f"{pickle_path}all_df_1e3_100E.pkl")

