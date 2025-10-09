class Collm_Config:
    def __init__(self):
        self.device = 'cuda:0'
        self.base_model = "/home/lixy134/Data/llama3_8B_instruct"
        
        self.sm = 'din'
        self.data = 'Beauty' #'Toys_and_Games'#'lenovo'#'Books'#'Sports_and_Outdoors'# ##

        if self.data == 'Beauty':
            self.sm_checkpoint = '/home/lixy134/GANPrompt/log/seq_baseline/Beauty_din_768/checkpoints/epoch_55.pth'
            self.lora_checkpoint = '/home/lixy134/GANPrompt/log/TALLRec_llama3/oritrain_ori_testBeauty/checkpoint-50'
        if self.data == 'Toys_and_Games':
            self.sm_checkpoint = '/home/lixy134/GANPrompt/log/seq_baseline/Toys_and_Games_din_768/checkpoints/epoch_23.pth'
            self.lora_checkpoint = '/home/lixy134/GANPrompt/log/TALLRec_llama3/oritrain_ori_testToys_and_Games/checkpoint-20'
        if self.data == 'Sports_and_Outdoors':
            self.sm_checkpoint = '/home/lixy134/GANPrompt/log/seq_baseline/Sports_and_Outdoors_din_768/checkpoints/epoch_49.pth'
            self.lora_checkpoint = '/home/lixy134/GANPrompt/log/TALLRec_llama3/oritrain_ori_testSports_and_Outdoors/checkpoint-10'
        if self.data == 'Books':
            self.sm_checkpoint = '/home/lixy134/GANPrompt/log/seq_baseline/Books_din_768/checkpoints/epoch_42.pth'
            self.lora_checkpoint = '/home/lixy134/GANPrompt/log/TALLRec_llama3/oritrain_ori_testBooks/checkpoint-40'
        if self.data == 'lenovo':
            self.sm_checkpoint = '/home/lixy134/GANPrompt/log/seq_baseline/lenovo_din_768/checkpoints/epoch_24.pth'
            self.lora_checkpoint = '/home/lixy134/GANPrompt/log/TALLRec_llama3/oritrain_ori_testlenovo/checkpoint-10'

        self.mlp = True
        self.lora = False#True#
        self.sm_train = False# True#

        self.embedding_size = 768
        self.train_batch_size = 2
        self.test_batch_size = 20
        self.learning_rate = 2e-4
        # self.warm_rate = 0.01

        self.weight_decay = 1e-3
        self.epochs = 30
        self.interval = 10
        
        self.gan_train = True
        self.gan_test = False   
        
        if self.gan_train:
            self.train_data = '/home/lixy134/GANPrompt/data/'+self.data +'/max_seq_train_neg1_all.json'
            if self.gan_test:
                self.test_data = '/home/lixy134/GANPrompt/data/'+self.data +'/gan_seq_test_neg9_all.json'
                self.log_path = '/home/lixy134/GANPrompt/log/PromptGAN_llama3/train_g_test_g_' + self.data + 'lr'+str(self.learning_rate)
            else:
                self.test_data = '/home/lixy134/GANPrompt/data/'+self.data +'/seq_test_neg9_all.json'
                self.log_path = '/home/lixy134/GANPrompt/log/PromptGAN_llama3/train_g_test_o_' + self.data + 'lr'+str(self.learning_rate)
        else:
            self.train_data = '/home/lixy134/GANPrompt/data/'+self.data +'/seq_train_neg1_all.json'
            if self.gan_test:
                self.test_data = '/home/lixy134/GANPrompt/data/'+self.data +'/gan_seq_test_neg9_all.json'
                self.log_path = '/home/lixy134/GANPrompt/log/PromptGAN_llama3/train_o_test_g_' + self.data + 'lr'+str(self.learning_rate)
            else:
                self.test_data = '/home/lixy134/GANPrompt/data/'+self.data +'/seq_test_neg9_all.json'
                self.log_path = '/home/lixy134/GANPrompt/log/PromptGAN_llama3/train_o_test_o_' + self.data + 'lr'+str(self.learning_rate)
        # for collm
        self.log_path = '/home/lixy134/GANPrompt/log/Collm_baseline_llama3/testtime_'+self.data

        self.log_path = self.log_path + '_' + self.sm
        self.group_samper = False
        if self.lora:
            self.log_path = self.log_path + '_lora'
        if self.sm_train:
            self.log_path = self.log_path + '_smtrain'

        self.load_in_8bit = False
        self.checkpoint_path = self.log_path + '/checkpoints'

        self.train_continue = 0

        if self.train_continue:
            self.log_path = self.log_path + str(self.train_continue)
            if self.sm:
                self.sm_checkpoint = self.checkpoint_path + "/model_{}_sm.pth".format(self.train_continue)
            if self.mlp:
                self.mlp_checkpoint = self.checkpoint_path + "/model_{}_mlp.pth".format(self.train_continue)

