"""مولّد تلقائياً — مكتبة bgc_prophet لـ APL.

مكتبة bgc_prophet للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية bgc_prophet، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

BGC_PROPHET_FUNCS = {
    "بجك_بروفيت_ترين_باتش_3_لينير_باتش_3_لينير": "bgc_prophet.train.batch3Linear.batch3Linear",
    "بجك_بروفيت_ترين_باتش_3_لينير_باتش_3_لينير_ريسيت_باراميتيرس": "bgc_prophet.train.batch3Linear.batch3Linear.reset_parameters",
    "بجك_بروفيت_ترين_باتش_3_لينير_باتش_3_لينير_فوروارد": "bgc_prophet.train.batch3Linear.batch3Linear.forward",
    "بجك_بروفيت_ترين_باتش_3_لينير_باتش_3_لينير_يكسترا_ريبر": "bgc_prophet.train.batch3Linear.batch3Linear.extra_repr",
    "بجك_بروفيت_ترين_بيانات_BGC_لابيلس_داتاسيت": "bgc_prophet.train.data.BGCLabelsDataset",
    "بجك_بروفيت_ترين_بيانات_بيانات_ريدير": "bgc_prophet.train.data.DataReader",
    "بجك_بروفيت_ترين_فوكال_لوس_فوكال_لوس": "bgc_prophet.train.focal_loss.FocalLoss",
    "بجك_بروفيت_ترين_فوكال_لوس_فوكال_لوس_فوروارد": "bgc_prophet.train.focal_loss.FocalLoss.forward",
    "بجك_بروفيت_ترين_فينال_فال_فينال_فاليداتيون": "bgc_prophet.train.final_val.final_validation",
    "بجك_بروفيت_ترين_فينال_فال_فينال_فاليداتيون_بلوت_تو": "bgc_prophet.train.final_val.final_validation.plot_two",
    "بجك_بروفيت_ترين_فينال_فال_فينال_فاليداتيون_بلوت_ستيب": "bgc_prophet.train.final_val.final_validation.plot_step",
    "بجك_بروفيت_ترين_فينال_فال_فينال_فاليداتيون_تابل": "bgc_prophet.train.final_val.final_validation.table",
    "بجك_بروفيت_ترين_فينال_فال_فينال_فاليداتيون_نتيجة": "bgc_prophet.train.final_val.final_validation.result",
    "بجك_بروفيت_ترين_كلاسيفير_ترانسفورمير_كلاسيفير": "bgc_prophet.train.classifier.transformerClassifier",
    "بجك_بروفيت_ترين_كلاسيفير_ترانسفورمير_كلاسيفير_فوروارد": "bgc_prophet.train.classifier.transformerClassifier.forward",
    "بجك_بروفيت_ترين_لوس_ترين_لوس": "bgc_prophet.train.loss.trainLoss",
    "بجك_بروفيت_ترين_لوس_ترين_لوس_فوروارد": "bgc_prophet.train.loss.trainLoss.forward",
    "بجك_بروفيت_ترين_موديل_بوسيتيونال_ينكودينج": "bgc_prophet.train.model.PositionalEncoding",
    "بجك_بروفيت_ترين_موديل_بوسيتيونال_ينكودينج_فوروارد": "bgc_prophet.train.model.PositionalEncoding.forward",
    "بجك_بروفيت_ترين_موديل_ترانسفورمير_ينكودير_نيت": "bgc_prophet.train.model.transformerEncoderNet",
    "بجك_بروفيت_ترين_موديل_ترانسفورمير_ينكودير_نيت_فوروارد": "bgc_prophet.train.model.transformerEncoderNet.forward",
    "بجك_بروفيت_ترين_موديل_فيت_لير": "bgc_prophet.train.model.FeatLayer",
    "بجك_بروفيت_ترين_موديل_فيت_لير_فوروارد": "bgc_prophet.train.model.FeatLayer.forward",
    "بجك_بروفيت_ترين_وتيلس_اقرأ_ملف": "bgc_prophet.train.utils.read_file",
    "بجك_بروفيت_ترين_وتيلس_هل_BGC_راتيو": "bgc_prophet.train.utils.isBGCRatio",
    "بجك_بروفيت_ترين_وتيلس_يفالوات": "bgc_prophet.train.utils.evaluate",
    "بجك_بروفيت_كوماند_أساس_كوماند_أساس_كوماند": "bgc_prophet.command.baseCommand.baseCommand",
    "بجك_بروفيت_كوماند_أساس_كوماند_أساس_كوماند_أضف_ارجومينتس": "bgc_prophet.command.baseCommand.baseCommand.add_arguments",
    "بجك_بروفيت_كوماند_أساس_كوماند_أساس_كوماند_هاندل": "bgc_prophet.command.baseCommand.baseCommand.handle",
    "بجك_بروفيت_كوماند_اوتبوت_اوتبوت_فورماتير": "bgc_prophet.command.output.outputFormatter",
    "بجك_بروفيت_كوماند_اوتبوت_اوتبوت_فورماتير_اوتبوت": "bgc_prophet.command.output.outputFormatter.output",
    "بجك_بروفيت_كوماند_اوتبوت_اوتبوت_فورماتير_حمّل": "bgc_prophet.command.output.outputFormatter.load",
    "بجك_بروفيت_كوماند_اوتبوت_اوتبوت_فورماتير_ساف": "bgc_prophet.command.output.outputFormatter.save",
    "بجك_بروفيت_كوماند_اوتبوت_اوتبوت_فورماتير_ورجانيز": "bgc_prophet.command.output.outputFormatter.organize",
    "بجك_بروفيت_كوماند_اوتبوت_اوتبوت_كوماند": "bgc_prophet.command.output.outputCommand",
    "بجك_بروفيت_كوماند_اوتبوت_اوتبوت_كوماند_أضف_ارجومينتس": "bgc_prophet.command.output.outputCommand.add_arguments",
    "بجك_بروفيت_كوماند_اوتبوت_اوتبوت_كوماند_هاندل": "bgc_prophet.command.output.outputCommand.handle",
    "بجك_بروفيت_كوماند_بريديكت_إنشاء_بريديكت_بارسير": "bgc_prophet.command.predict.create_predict_parser",
    "بجك_بروفيت_كوماند_بريديكت_بريديكت_كوماند": "bgc_prophet.command.predict.predictCommand",
    "بجك_بروفيت_كوماند_بريديكت_بريديكت_كوماند_أضف_ارجومينتس": "bgc_prophet.command.predict.predictCommand.add_arguments",
    "بجك_بروفيت_كوماند_بريديكت_بريديكت_كوماند_هاندل": "bgc_prophet.command.predict.predictCommand.handle",
    "بجك_بروفيت_كوماند_بريديكت_جين_بريديكتير": "bgc_prophet.command.predict.genePredicter",
    "بجك_بروفيت_كوماند_بريديكت_جين_بريديكتير_بريديكت": "bgc_prophet.command.predict.genePredicter.predict",
    "بجك_بروفيت_كوماند_بريديكت_جين_بريديكتير_ساف": "bgc_prophet.command.predict.genePredicter.save",
    "بجك_بروفيت_كوماند_بيبلين_بيبلين_كوماند": "bgc_prophet.command.pipline.piplineCommand",
    "بجك_بروفيت_كوماند_بيبلين_بيبلين_كوماند_أضف_ارجومينتس": "bgc_prophet.command.pipline.piplineCommand.add_arguments",
    "بجك_بروفيت_كوماند_بيبلين_بيبلين_كوماند_هاندل": "bgc_prophet.command.pipline.piplineCommand.handle",
    "بجك_بروفيت_كوماند_بيبلين_بيبلين_مودول": "bgc_prophet.command.pipline.piplineModule",
    "بجك_بروفيت_كوماند_بيبلين_بيبلين_مودول_بروسيس": "bgc_prophet.command.pipline.piplineModule.process",
    "بجك_بروفيت_كوماند_قسّم_قسّم_جينوم": "bgc_prophet.command.split.split_genome",
    "بجك_بروفيت_كوماند_قسّم_قسّم_كوماند": "bgc_prophet.command.split.splitCommand",
    "بجك_بروفيت_كوماند_قسّم_قسّم_كوماند_أضف_ارجومينتس": "bgc_prophet.command.split.splitCommand.add_arguments",
    "بجك_بروفيت_كوماند_قسّم_قسّم_كوماند_هاندل": "bgc_prophet.command.split.splitCommand.handle",
    "بجك_بروفيت_كوماند_قسّم_قسّم_مودول": "bgc_prophet.command.split.splitModule",
    "بجك_بروفيت_كوماند_قسّم_قسّم_مودول_قسّم_جينوميس": "bgc_prophet.command.split.splitModule.split_genomes",
    "بجك_بروفيت_كوماند_كلاسيفي_جين_كلاسيفير": "bgc_prophet.command.classify.geneClassifier",
    "بجك_بروفيت_كوماند_كلاسيفي_جين_كلاسيفير_بروسيس": "bgc_prophet.command.classify.geneClassifier.process",
    "بجك_بروفيت_كوماند_كلاسيفي_جين_كلاسيفير_ساف": "bgc_prophet.command.classify.geneClassifier.save",
    "بجك_بروفيت_كوماند_كلاسيفي_جين_كلاسيفير_كلاسيفي": "bgc_prophet.command.classify.geneClassifier.classify",
    "بجك_بروفيت_كوماند_كلاسيفي_كلاسيفي_كوماند": "bgc_prophet.command.classify.classifyCommand",
    "بجك_بروفيت_كوماند_كلاسيفي_كلاسيفي_كوماند_أضف_ارجومينتس": "bgc_prophet.command.classify.classifyCommand.add_arguments",
    "بجك_بروفيت_كوماند_كلاسيفي_كلاسيفي_كوماند_هاندل": "bgc_prophet.command.classify.classifyCommand.handle",
    "بجك_بروفيت_كوماند_ورجانيز_ورجانيز_جينوم": "bgc_prophet.command.organize.organize_genome",
    "بجك_بروفيت_كوماند_ورجانيز_ورجانيز_كوماند": "bgc_prophet.command.organize.organizeCommand",
    "بجك_بروفيت_كوماند_ورجانيز_ورجانيز_كوماند_أضف_ارجومينتس": "bgc_prophet.command.organize.organizeCommand.add_arguments",
    "بجك_بروفيت_كوماند_ورجانيز_ورجانيز_كوماند_هاندل": "bgc_prophet.command.organize.organizeCommand.handle",
    "بجك_بروفيت_كوماند_ورجانيز_ورجانيز_مودول": "bgc_prophet.command.organize.organizeModule",
    "بجك_بروفيت_كوماند_ورجانيز_ورجانيز_مودول_ساف": "bgc_prophet.command.organize.organizeModule.save",
    "بجك_بروفيت_كوماند_ورجانيز_ورجانيز_مودول_ورجانيز_جينوميس": "bgc_prophet.command.organize.organizeModule.organize_genomes",
    "بجك_بروفيت_كوماند_يكستراكت_شغّل": "bgc_prophet.command.extract.run",
    "بجك_بروفيت_كوماند_يكستراكت_يكستراكت_كوماند": "bgc_prophet.command.extract.ExtractCommand",
    "بجك_بروفيت_كوماند_يكستراكت_يكستراكت_كوماند_أضف_ارجومينتس": "bgc_prophet.command.extract.ExtractCommand.add_arguments",
    "بجك_بروفيت_كوماند_يكستراكت_يكستراكت_كوماند_هاندل": "bgc_prophet.command.extract.ExtractCommand.handle",
    "بجك_بروفيت_مين_مين": "bgc_prophet.main.main",
}

BGC_PROPHET_CONSTS = {
}

IMPORT_MODULES = ['bgc_prophet', 'bgc_prophet.command.baseCommand', 'bgc_prophet.command.classify', 'bgc_prophet.command.extract', 'bgc_prophet.command.organize', 'bgc_prophet.command.output', 'bgc_prophet.command.pipline', 'bgc_prophet.command.predict', 'bgc_prophet.command.split', 'bgc_prophet.main', 'bgc_prophet.train.batch3Linear', 'bgc_prophet.train.classifier', 'bgc_prophet.train.data', 'bgc_prophet.train.final_val', 'bgc_prophet.train.focal_loss', 'bgc_prophet.train.loss', 'bgc_prophet.train.model', 'bgc_prophet.train.utils']
IMPORT_CHECK = r"(?<![\w.])(?:bgc_prophet)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

BGC_PROPHET_HELP = [
    "# bgc_prophet - مكتبة bgc_prophet للغة APL",
]

_BGC_PROPHET_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _bgc_prophet_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in BGC_PROPHET_CONSTS:
        return BGC_PROPHET_CONSTS[word]
    if word in BGC_PROPHET_FUNCS:
        return BGC_PROPHET_FUNCS[word] + (open_paren or "")
    return match.group(0)


def BGC_PROPHET_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _BGC_PROPHET_TOKEN.sub(_bgc_prophet_replace, text)
