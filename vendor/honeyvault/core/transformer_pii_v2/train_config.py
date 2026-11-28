from argparse import Namespace
TRANSFORMER_DATA_PROCESS_MODE=True

hparams = Namespace(
    # name='rootkit',
    # name='ClixSense_uname_only',
    # name='csdn_10x_bert_uname_only',
    # name='10%data_epoch_10_gpu_2_no_16mixed',
    # name='new_700w_single_pw_epoch_5',
    name='transformer_best_attack_fake_100w_single_pw_epoch_5',

    ntoken=98,
    d_model=768,
    d_hid=768 * 4,
    nhead=12,
    nlayer=12,
    dropout=0.1,

    # temperature=1.,
    learning_rate=1e-4,
    warmup=1000,
    batch_size=32,
    mask_prob=0.0,

    # min_len=1,
    # max_len=24,

    # dataset=r"/workspace/honeyvault/raid_forums_user_data_handle/new_data/new_uname_website_id_p_merge_shuffled_only_pw_train_700w.txt",
    dataset=r"/workspace/honeyvault/bert_attack_temp_data/new_single_pw_transformer_1000000/fake_train_data_single_pw.txt",

    # dataset='/pwdatasets/pii/rootkit_train.csv',
    # dataset='/pwdatasets/pii/csdn_train.csv',
    # trainset_ratio=0.95,
    trainset_ratio=0.95,
    max_epochs=5,
    gradient_clip_val=0.5,

    random_seed=114514,
)

