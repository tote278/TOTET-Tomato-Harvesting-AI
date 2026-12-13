"""Synthetic metadata-only HEF reader tests: never parse/compile HEF or change tensors."""
import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reports'))

def fixture():
    order=[];edges=[]
    edges.append({'layer_info':{'name':'best/input_layer1','edge_layer_base':{'height':640,'width':640,'features':3,'data_bytes':1}},
                  'context_switch_info':{}})
    for scale,side in enumerate((80,40,20)):
        for branch,channels in ((2,64),(3,1),(4,18)):
            name=f'best/out{scale}_{branch}';order.append(name)
            edges.append({'direction':'PROTO__EDGE_LAYER_DIRECTION__DEVICE_TO_HOST',
                'layer_info':{'name':name,'edge_layer_base':{'height':side,'width':side,'features':channels,
                    'padded_features':24 if channels==18 else channels,'data_bytes':1},
                    'original_names':[f'/model.23/cv{branch}.{scale}/cv{branch}.{scale}.2/Conv']},
                'context_switch_info':{}})
    row={'layout':{'partial_clusters_layout_bitmap':51},'sorted_outputs_order':order,
         'enum_defaults':{'direction':'PROTO__EDGE_LAYER_DIRECTION__HOST_TO_DEVICE',
                          'connection':'PROTO__EDGE_CONNECTION_TYPE__BOUNDARY'},
         'contexts':[{'context_index':0,'metadata':{'edge_layers':edges}}]}
    other=copy.deepcopy(row);other['layout']['partial_clusters_layout_bitmap']=204
    return [row,other]

class NativeLayoutTests(unittest.TestCase):
    def reader(self):
        from wur_hef_tensor_contract import inspect_native_pose_layouts
        return inspect_native_pose_layouts

    def test_all_layouts_preserve_native_order_and_logical18_physical24(self):
        layouts=fixture();result=self.reader()(layouts)
        self.assertEqual(result['status'],'PASS');self.assertEqual(len(result['layouts']),2)
        self.assertEqual(result['layouts'][0]['ordered_output_names'],layouts[0]['sorted_outputs_order'])
        self.assertEqual(result['layouts'][0]['ordered_shapes'][2],[80,80,18])
        self.assertEqual(result['layouts'][0]['output_metadata'][2]['padded_features'],24)
        self.assertFalse(result['tensor_data_modified'])

    def test_swapped_native_order_is_blocked_never_sorted_to_fit(self):
        layouts=fixture();order=layouts[0]['sorted_outputs_order'];order[1],order[2]=order[2],order[1]
        result=self.reader()(layouts)
        self.assertEqual(result['status'],'FAIL');self.assertEqual(result['layouts'][0]['ordered_output_names'],order)

    def test_one_bad_layout_blocks_all_not_just_first_layout_selected(self):
        layouts=fixture();layouts[1]['contexts'][0]['metadata']['edge_layers'][3]['layer_info']['edge_layer_base']['features']=21
        self.assertEqual(self.reader()(layouts)['status'],'FAIL')

    def test_intermediate_context_edges_are_not_external_pose_outputs(self):
        layouts=fixture()
        for row in layouts:
            row['contexts'][0]['metadata']['edge_layers'].append({'direction':'PROTO__EDGE_LAYER_DIRECTION__DEVICE_TO_HOST',
                'layer_info':{'name':'best/intermediate','edge_layer_base':{'height':80,'width':80,'features':128}},
                'context_switch_info':{'edge_connection_type':'PROTO__EDGE_CONNECTION_TYPE__INTERMEDIATE'}})
        self.assertEqual(self.reader()(layouts)['status'],'PASS')

    def test_missing_input_or_unverified_protobuf_default_blocks(self):
        layouts=fixture();layouts[0]['contexts'][0]['metadata']['edge_layers'].pop(0)
        self.assertEqual(self.reader()(layouts)['status'],'FAIL')
        layouts=fixture();layouts[0]['enum_defaults']['connection']='UNKNOWN'
        self.assertEqual(self.reader()(layouts)['status'],'FAIL')

if __name__=='__main__':unittest.main()
