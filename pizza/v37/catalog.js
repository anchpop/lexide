// One bundle per language reads both yap grams and text.
export const voiceUrl = (hash) => `https://voices.yap.town/${hash}.safetensors`;
export const voices = new Map([
    ['eng', '29235771efdd98b6bd4d974dc78c8c756d56cb4a3a4c9a49f940e42ab5d058bf'],
    ['fra', 'bb0f4f497ef527fa4ad9839ce3ccb9c52b05ba25bde71faf0a4ed04249cf3a08'],
    ['deu', '16b980cc3f83343fad5e9470587e387f8376e79166efb5adf7e3459287cf2ea7'],
    ['ita', '10eb3463019b75eede42fbb9d16fb487a82406c2278ab25912f215495a7c71c7'],
    ['spa-es', 'db462d171a812ed26cfb1623f78521d8f4d80a2ed8a34c65babab435e4a8edd0'],
    ['spa', '360834e282af870d92da78c20231070ba86f6c5d0e6aea20de8434cea1b28a97'],
    ['por', '00b8f899e256caacba620eb5aa4784acfa055ba2c32393d99deba5aefd78e7e9'],
    ['rus', '644cc51893cc10b506c96d4a4d5c888103a8f5f414d6dc8af5d69792a6ce3355'],
    ['hin', '28c067b76c274389dcd0c59e81825282916682e8c359ff5d03d9a47b0f7d2f0b'],
    ['zho-hans', '197c524e2d2942174ae9ea9ee7c79c465b03d1c348f5f2bf9ca4443c84c71fb2'],
    ['jpn', '148c8ba70d4d262c769c505a8e9784bc530539e6863bbf6d94d5efb3bb6826e4'],
    ['kor', '8dbbe2883b0f2e80cf947b8c256a6ac53e252f4cc8a34cdc6a174bf2ebe55e05'],
    ['tha', '661506d03b0dad5f79605f70c0adf135ddc9ec9af3bc2a2d162eb7ce541de5bc'],
]);
