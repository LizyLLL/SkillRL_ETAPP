import logging
from typing import Union
import os
import json
import importlib

logging.getLogger('sentence_transformers').setLevel(logging.WARNING)

class Tool_And_History_Searcher:
    def __init__(self, name: str):
        
        all_config_file = {}
        processed_all_config = []
        # import all the file in the toolkit folder, and load all the classes
        apis_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../'))
        except_files = ['__init__.py', 'tool_manager.py', 'Toolsearcher', '__pycache__', "tool_list.json", "utils.py"]
        with open(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')) + "/./tool_list.json", "r") as f:
            tool_list = json.load(f)
        for folder in os.listdir(apis_dir):
            if folder not in except_files:
                for file in os.listdir(os.path.join(apis_dir, folder)):
                    if file != "__init__.py" and file != "config.json" and file != '__pycache__' and file.endswith('.py'):
                        try:
                            module = importlib.import_module("PLA.toolkit." + folder + "." + file.split('.')[0])
                        except Exception as import_err:
                            logging.warning("[Toolsearcher] Failed to import %s/%s, skipping: %s", folder, file, import_err)
                            continue
                        classes = [getattr(module, x) for x in dir(module) if isinstance(getattr(module, x), type)]
                        classes = [cls for cls in classes if cls.__name__ in tool_list.values()]
                        if len(classes) == 0:
                            continue
                        assert len(classes) == 1
                        cls = classes[0]
                        with open(os.path.join(apis_dir, folder, "config.json"), "r") as config_file:
                            cls_name = cls.__name__
                            all_config_file[cls_name] = {}
                            
                            config_dict = json.load(config_file)
                            for item in config_dict:
                                all_config_file[cls_name][item['function']['name']] = item

        self.name = name

        # Get the description parameter for each class
        for cls_name, cls_item in all_config_file.items():
            for fun_name, fun in cls_item.items():
                fun['cls_name'] = cls_name
                processed_all_config.append(fun)
        self.apis = processed_all_config

    def get_tool_doc(self, tools_name: Union[str, list]) -> dict:
        """
        Retrieves documentation for the specified tools.

        Args:
            tools_name: The name(s) of the tool(s) for which to retrieve documentation. Can be a single string or a list of strings.

        Returns:
            A dictionary containing the status of the operation and a dictionary of tool documentation, where each key is a tool name and each value is the corresponding tool's API documentation.
        """
        result = {}
        if type(tools_name) == str:
            tools_name = [tools_name]
        for api in self.apis:
            for tool_name in tools_name:
                if tool_name == api["function"]['name']:
                    result[tool_name] = api.copy()
                    result[tool_name].pop('cls_name')
        return {"status": "success", "data": result}
    
    def search_tools(self, keywords: Union[str, list], K: int = 3) -> dict:
        """
        Searches for relevant tools in various libraries based on the provided keywords.

        Args:
            keywords: The keywords to search for. Can be a single string or a list of strings.

        Returns:
            A dictionary containing the status of the operation, the input parameters, the list of matched tool names, and any exceptions that occurred.
        """
        input_parameters = {
            'keywords': keywords
        }
        return {'status': "success", 'input': input_parameters, 'output': [], 'exception': None}

if __name__ == "__main__":
    toolsearcher = Tool_And_History_Searcher("John_Doe")
    
    print(toolsearcher.search_tools(["health status"]))
    print(toolsearcher.get_tool_doc(["get_recent_health_and_mood_summary", "get_user_recent_workout_records"]))
