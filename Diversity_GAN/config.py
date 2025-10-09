data_dict = {
    'Beauty': {
        'seq_title': ['hair', 'face', 'nail', 'skin', 'eye'],
        'seq_description': ['hair', 'skin', 'color', 'makeup', 'aging'],
        'dir_title': ['hair', 'cream', 'mascara', 'blush', 'cosmetics'],
        'dir_description': ["puzzles", "dolls", "toys", "lego", "baby"],
        'dir_summary': ["hair", "color", "love", "skin", "makeup"],
        'dir_review': ["hair", "skin", "color", "makeup", "brushes"]},
    'Sports_and_Outdoors': {
        'seq_title': ["firearms", "weapons", "safety", "rifle", "bicycles"],
        'seq_description': ["safety", "firearms", "weapons", "grip", "target"],
        'dir_title': ["knives", "sight", "black", "grip", "scope"],
        'dir_description': ["puzzle", "toys", "lego", "dolls", "puzzles"],
        'dir_summary': ["knives", "football", "game", "safety", "water"],
        'dir_review': ["safety", "firearms", "rifle", "knives", "grip"]},
    'Toys_and_Games': {
        'seq_title': ["lego", "monsters", "barbie", "games", "puzzles"],
        'seq_description': ["puzzles", "children", "toys", "lego", "Beauty"],
        'dir_title': ["melissa", "lego", "monster", "game", "puzzle"],
        'dir_description': ["puzzles", "lego", "dolls", "children", "fun"],
        'dir_summary': ["puzzles", "fun", "lego", "cute", "dolls"],
        'dir_review': ["puzzles", "lego", "dolls", "puzzle", "color"]},
    'Books':{
        'dir_title':['love', 'life', 'death', 'christmas','vampires'],
        'dir_description':["romance", "love", "life", "murder", "vampires"]},
    'lenovo':{
        'dir_title':['好', '酷', '颜色', '价格','游戏'],
        'seq_title':['好', '性能', '颜色', '价格','正品']}}


class T5Config():
    model_name = '/home/lixy134/Data/t5-base'

    device = 'cuda:1'
    show = 20
    BCE = 'pos'

    epochs = 5
    interval = 100
 
    data = ['Toys_and_Games'] #  'Sports_and_Outdoors' 'Books'
    task = ['dir_title', 'dir_description'] # 'dir_summary','dir_review', 'seq_description', 'dir_description' ['dir_title']
    attr_num = 1

    batch_size = 32 * (1+attr_num)

    dim = 768

    learning_rate_g = 1e-5
    learning_rate_d = 1e-5
    max_tokens = 256
    train_discriminator_epoch = 2
    show_step = 100
    show_num = 100

    train_param = 'encoder_only'

    D_start_epoch = 0
    cos_weight = 0.1 #0
    js_weight = 10 #0
    ablation = ''
    if cos_weight != 0:
        ablation += '_cos' + str(cos_weight)
    if js_weight != 0:
        ablation += '_js' + str(js_weight)
    
    data_labels = {}
    data_set = []
    log_name = ''
    for i in data:
        log_name += '[' + i + ']'
        for j in task:
            log_name += '<' + j + '>'
            data_set.append(i + '_' + j + '.csv')
            attr_list = data_dict[i][j]
            for attr in attr_list[:attr_num]:
                data_set.append(i + '_' + j + '_' + attr + '.csv')
    log_name += '_attr' + str(attr_num) + ablation


    if BCE == 'pos':
        log_path = '/home/lixy134/GANPrompt/log/Diversity_GAN/posBCE' + log_name
    if BCE == 'neg':
        log_path = '/home/lixy134/GANPrompt/log/Diversity_GAN/negBCE' + log_name
    checkpoint_path = log_path + '/checkpoints/'

    def __str__(self):
        return f"""Model Name: {self.model_name}
Device: {self.device}
Batch Size: {self.batch_size}
Epochs: {self.epochs}
Interval: {self.interval}
Data: {self.data}
Tasks: {self.task}
Attribute Number: {self.attr_num}
Dimension: {self.dim}
Learning Rate G: {self.learning_rate_g}
Learning Rate D: {self.learning_rate_d}
Max Tokens: {self.max_tokens}
Train Discriminator Epoch: {self.train_discriminator_epoch}
Show Step: {self.show_step}
Show Num: {self.show_num}
Training Parameter: {self.train_param}
D Start Epoch: {self.D_start_epoch}
Data Set: {self.data_set}
Log Name: {self.log_name}
Log Path: {self.log_path}
Checkpoint Path: {self.checkpoint_path}
"""