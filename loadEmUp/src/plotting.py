# file for  plots
import matplotlib
matplotlib.use('Agg')  # do this before importing pyplot
import matplotlib.pyplot as plt
import pickle


def check_save_path(save_location):
    if save_location is not None:
        if save_location[-1]!= '/':
            save_location = save_location+'/'
    return save_location


def learning_curve(t_loss, v_loss, save_location,run_name:str):
    fig = plt.figure()
    save_location = check_save_path(save_location)
    print(f"SAVING TO ... {save_location}")
    lab = "Learning Curve "+run_name
    font1 = {'family':'serif','color':'darkblue','size':16}
    font2 = {'family':'serif','color':'darkblue','size':15}
    
    plt.plot(range(len(t_loss)), t_loss, label ='Training loss')
    plt.plot(range(len(v_loss)), v_loss, label='Validation loss')
    plt.title(run_name+"\n Learning Curve ", font1)
    plt.xlabel('Epochs', font2)
    plt.ylabel('Loss', font2)
    #plt.yscale("log")
    plt.legend()
    if save_location != None:
        plt.savefig(save_location+lab+'.png',  bbox_inches="tight") #run_name
    else:
        print("Save Location Not Specified!")
    plt.show()

def accuracy_curve(t_accuracy_list, v_accuracy_list,save_location,run_name:str):
    save_location = check_save_path(save_location)
    fig = plt.figure()
    lab = "Accuracy Curve"+run_name
    font1 = {'family':'serif','color':'darkblue','size':16}
    font2 = {'family':'serif','color':'darkblue','size':15}

    plt.title(run_name+"\n Accuracy Curve", font1)
    plt.plot(range(len(t_accuracy_list)), t_accuracy_list, label ='Training accuracy')
    plt.plot(range(len(v_accuracy_list)), v_accuracy_list, label='Validation accuracy')
    plt.xlabel('Epochs', font2)
    plt.ylabel('Accuracy', font2)
    plt.legend()
    if save_location != None:
        plt.savefig(save_location+'/'+lab+'.png', format='png',  bbox_inches="tight")
    else:
        print("Save Location Not Specified!")
    plt.show()

def open_pickle(save_location, file_name):
    with open(save_location+file_name, 'rb') as f:
        save_dict = pickle.load(f)
    return save_dict


